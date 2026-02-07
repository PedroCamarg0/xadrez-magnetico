import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import minimum_filter
import os
try:
    from numba import jit
    NUMBA_DISPONIVEL = True
except ImportError:
    NUMBA_DISPONIVEL = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
# --- CONFIGURAÇÕES CALIBRADAS (Distância Mínima: 3 CASAS) ---
TAMANHO_TABULEIRO = 10.0   # cm
DIVISOES = 15              # Grid 15x15
CELL_SIZE = TAMANHO_TABULEIRO / DIVISOES # ~0.66 cm

RESOLUCAO = 500           

# --- FÍSICA PESADA ---
# Colapso ocorre se distância < 3.5 casas.
# Distância 3 (2.0cm) = Força ~5600 (GAME OVER)
# Distância 4 (2.6cm) = Força ~1700 (SEGURO)
LIMITE_SNAP = 3000.0       
CONSTANTE_M = 90000.0      # Força aumentada drasticamente

RAIO_BOLA = 0.4            
# O círculo vermelho agora é grande, cobrindo 3.5 casas de raio
RAIO_COLISAO = CELL_SIZE * 3.5  # ~2.33 cm 

# Estado do jogo
bolas_existentes = []
jogo_ativo = True 
bola_colapsada_idx = None 
forca_colapso = 0         

# --- FUNÇÕES AUXILIARES ---
def snap_to_grid(x_mouse, y_mouse):
    ix = int(x_mouse / CELL_SIZE)
    iy = int(y_mouse / CELL_SIZE)
    ix = max(0, min(DIVISOES - 1, ix))
    iy = max(0, min(DIVISOES - 1, iy))
    cx = ix * CELL_SIZE + CELL_SIZE/2
    cy = iy * CELL_SIZE + CELL_SIZE/2
    return cx, cy, ix, iy

def casa_ocupada(cx, cy):
    for bx, by, _ in bolas_existentes:
        if np.sqrt((cx-bx)**2 + (cy-by)**2) < 0.1:
            return True
    return False

# --- MOTOR DE FÍSICA ---
def calcular_forca_resultante(idx_alvo, lista_bolas):
    """Calcula força resultante em uma bola (usa JIT se disponível)."""
    if NUMBA_DISPONIVEL and len(lista_bolas) >= 2:
        # Extrair dados para JIT
        bolas_x = np.array([b[0] for b in lista_bolas], dtype=np.float64)
        bolas_y = np.array([b[1] for b in lista_bolas], dtype=np.float64)
        bolas_ang = np.array([b[2] for b in lista_bolas], dtype=np.float64)
        return _calcular_forca_resultante_jit(idx_alvo, bolas_x, bolas_y, bolas_ang, CONSTANTE_M)
    else:
        # Fallback Python puro
        fx_total, fy_total = 0.0, 0.0
        x1, y1, ang1 = lista_bolas[idx_alvo]
        
        for i, (x2, y2, ang2) in enumerate(lista_bolas):
            if i == idx_alvo: continue
            dx, dy = x1 - x2, y1 - y2
            dist = np.maximum(np.sqrt(dx**2 + dy**2), 0.5)
            magnitude = CONSTANTE_M / (dist ** 4)
            fator_angular = np.abs(np.cos(ang1 - ang2)) + 0.5
            fx_total -= magnitude * (dx/dist) * fator_angular
            fy_total -= magnitude * (dy/dist) * fator_angular
            
        return np.sqrt(fx_total**2 + fy_total**2)

@jit(nopython=True, fastmath=True, cache=False)
def _calcular_forca_resultante_jit(idx_alvo, bolas_x, bolas_y, bolas_ang, const_m):
    """Versão JIT compilada de calcular_forca_resultante."""
    fx_total, fy_total = 0.0, 0.0
    x1 = bolas_x[idx_alvo]
    y1 = bolas_y[idx_alvo]
    ang1 = bolas_ang[idx_alvo]
    
    for i in range(len(bolas_x)):
        if i == idx_alvo:
            continue
        
        x2 = bolas_x[i]
        y2 = bolas_y[i]
        ang2 = bolas_ang[i]
        
        dx, dy = x1 - x2, y1 - y2
        dist_sq = dx*dx + dy*dy
        dist = np.sqrt(dist_sq)
        if dist < 0.5:
            dist = 0.5
        
        magnitude = const_m / (dist ** 4)
        
        cos_diff = np.cos(ang1 - ang2)
        fator_angular = np.abs(cos_diff) + 0.5
        
        fx_total -= magnitude * (dx/dist) * fator_angular
        fy_total -= magnitude * (dy/dist) * fator_angular
    
    return np.sqrt(fx_total*fx_total + fy_total*fy_total)

def verificar_estabilidade(bolas):
    if len(bolas) < 2: return False, None, 0.0
    for i in range(len(bolas)):
        forca = calcular_forca_resultante(i, bolas)
        if forca > LIMITE_SNAP: return True, i, forca
    return False, None, 0.0

@jit(nopython=True, fastmath=True, cache=False)
def _calcular_campo_ponto_jit(x, y, bolas_outras_x, bolas_outras_y, bolas_outras_ang, const_m):
    """Versão JIT compilada de calcular_campo_ponto para máxima velocidade."""
    bx, by = 0.0, 0.0
    for i in range(len(bolas_outras_x)):
        b_x = bolas_outras_x[i]
        b_y = bolas_outras_y[i]
        ang = bolas_outras_ang[i]
        
        rx, ry = x - b_x, y - b_y
        r_sq = rx*rx + ry*ry
        r = np.sqrt(r_sq)
        if r < 0.5:
            r = 0.5
        
        cos_ang = np.cos(ang)
        sin_ang = np.sin(ang)
        mx = cos_ang * const_m
        my = sin_ang * const_m
        
        mr_dot = mx*rx + my*ry
        fator = 1.0 / (r**5)
        
        bx += fator * (3*mr_dot*rx - mx*r_sq)
        by += fator * (3*mr_dot*ry - my*r_sq)
    
    return bx, by

def calcular_campo_ponto(x, y, bolas_outras):
    """Wrapper que usa JIT se disponível, caso contrário versão Python pura."""
    if NUMBA_DISPONIVEL and len(bolas_outras) > 0:
        # Extrair arrays para passar ao JIT
        bolas_outras_x = np.array([b[0] for b in bolas_outras], dtype=np.float64)
        bolas_outras_y = np.array([b[1] for b in bolas_outras], dtype=np.float64)
        bolas_outras_ang = np.array([b[2] for b in bolas_outras], dtype=np.float64)
        return _calcular_campo_ponto_jit(x, y, bolas_outras_x, bolas_outras_y, bolas_outras_ang, CONSTANTE_M)
    else:
        # Fallback Python puro
        bx, by = 0.0, 0.0
        for b_x, b_y, ang in bolas_outras:
            rx, ry = x - b_x, y - b_y
            r = np.maximum(np.sqrt(rx**2 + ry**2), 0.5)
            mx, my = np.cos(ang) * CONSTANTE_M, np.sin(ang) * CONSTANTE_M
            mr_dot = mx*rx + my*ry
            fator = 1.0 / (r**5)
            bx += fator * (3*mr_dot*rx - mx*(r**2))
            by += fator * (3*mr_dot*ry - my*(r**2))
        return bx, by

def relaxar_sistema(bolas, iteracoes=25):
    novas = [list(b) for b in bolas]
    if len(novas) < 2: return [tuple(b) for b in novas]
    
    for _ in range(iteracoes):
        for i in range(len(novas)):
            xi, yi, _ = novas[i]
            outras = novas[:i] + novas[i+1:]
            bx, by = calcular_campo_ponto(xi, yi, outras)
            novas[i][2] = np.arctan2(by, bx)
    return [tuple(b) for b in novas]

@jit(nopython=True, fastmath=True, cache=False)
def _calcular_campo_mapa_jit(X, Y, bolas_x, bolas_y, bolas_ang, const_m):
    """Versão JIT para calcular campo magnético em toda grade (parte vetorizada)."""
    resolucao = X.shape[0]
    Bx = np.zeros((resolucao, resolucao), dtype=np.float64)
    By = np.zeros((resolucao, resolucao), dtype=np.float64)
    
    for b_idx in range(len(bolas_x)):
        bx = bolas_x[b_idx]
        by = bolas_y[b_idx]
        ang = bolas_ang[b_idx]
        
        cos_ang = np.cos(ang)
        sin_ang = np.sin(ang)
        mx = cos_ang * const_m
        my = sin_ang * const_m
        
        for i in range(resolucao):
            for j in range(resolucao):
                rx = X[i, j] - bx
                ry = Y[i, j] - by
                r_sq = rx*rx + ry*ry
                r = np.sqrt(r_sq)
                if r < 0.4:
                    r = 0.4
                
                mr_dot = mx*rx + my*ry
                fator = 1.0 / (r**5)
                
                Bx[i, j] += fator * (3*mr_dot*rx - mx*r_sq)
                By[i, j] += fator * (3*mr_dot*ry - my*r_sq)
    
    return Bx, By

@jit(nopython=True, fastmath=True, cache=False)
def _encontrar_melhor_casa_jit(mag, X, Y, bolas_x, bolas_y, resolucao_grid, cell_size, 
                                tamanho_tabuleiro, raio_colisao):
    """Versão JIT para encontrar melhor casa e calcular magnitude."""
    mag_out = np.sqrt(mag[:, :, 0]**2 + mag[:, :, 1]**2)
    
    min_forca = float('inf')
    melhor_x = tamanho_tabuleiro / 2.0
    melhor_y = tamanho_tabuleiro / 2.0
    
    for i in range(resolucao_grid):
        for j in range(resolucao_grid):
            cx = i * cell_size + cell_size / 2.0
            cy = j * cell_size + cell_size / 2.0
            
            # Encontrar índices no mapa
            idx_x = int(cx / tamanho_tabuleiro * mag_out.shape[1])
            if idx_x >= mag_out.shape[1]:
                idx_x = mag_out.shape[1] - 1
            
            idx_y = int(cy / tamanho_tabuleiro * mag_out.shape[0])
            if idx_y >= mag_out.shape[0]:
                idx_y = mag_out.shape[0] - 1
            
            val_forca = mag_out[idx_y, idx_x]
            
            # Verificar se é segura (distância de todas as bolas)
            seguro = True
            for b_idx in range(len(bolas_x)):
                dx = cx - bolas_x[b_idx]
                dy = cy - bolas_y[b_idx]
                dist = np.sqrt(dx*dx + dy*dy)
                if dist < raio_colisao:
                    seguro = False
                    break
            
            if seguro and val_forca < min_forca:
                min_forca = val_forca
                melhor_x = cx
                melhor_y = cy
    
    return mag_out, melhor_x, melhor_y

def calcular_mapa():
    x = np.linspace(0, TAMANHO_TABULEIRO, RESOLUCAO)
    y = np.linspace(0, TAMANHO_TABULEIRO, RESOLUCAO)
    X, Y = np.meshgrid(x, y)
    
    if not bolas_existentes:
        z = np.zeros_like(X)
        return X, Y, z, z, z, [], (TAMANHO_TABULEIRO/2, TAMANHO_TABULEIRO/2)

    if NUMBA_DISPONIVEL:
        # Versão JIT
        bolas_x = np.array([b[0] for b in bolas_existentes], dtype=np.float64)
        bolas_y = np.array([b[1] for b in bolas_existentes], dtype=np.float64)
        bolas_ang = np.array([b[2] for b in bolas_existentes], dtype=np.float64)
        
        Bx, By = _calcular_campo_mapa_jit(X, Y, bolas_x, bolas_y, bolas_ang, CONSTANTE_M)
        
        Mag = np.sqrt(Bx**2 + By**2)
        
        # Encontrar melhor casa com JIT
        mag_combined = np.stack([Bx, By], axis=2)
        mag_out, melhor_x, melhor_y = _encontrar_melhor_casa_jit(
            mag_combined, X, Y, bolas_x, bolas_y, 
            DIVISOES, CELL_SIZE, TAMANHO_TABULEIRO, RAIO_COLISAO
        )
        
        melhor_casa = (melhor_x, melhor_y)
        
        # Casas seguras (lista simples)
        casas_seguras = []
        for i in range(DIVISOES):
            for j in range(DIVISOES):
                cx = i * CELL_SIZE + CELL_SIZE/2
                cy = j * CELL_SIZE + CELL_SIZE/2
                
                if casa_ocupada(cx, cy): 
                    continue
                
                # Verificar se é segura
                seguro = True
                for bx, by, _ in bolas_existentes:
                    if np.sqrt((cx-bx)**2 + (cy-by)**2) < RAIO_COLISAO:
                        seguro = False
                        break
                
                if seguro: 
                    casas_seguras.append((cx, cy))
        
    else:
        # Fallback Python puro
        Bx, By = np.zeros_like(X), np.zeros_like(X)
        for bx, by, ang in bolas_existentes:
            rx, ry = X - bx, Y - by
            r = np.maximum(np.sqrt(rx**2 + ry**2), 0.4)
            mx, my = np.cos(ang)*CONSTANTE_M, np.sin(ang)*CONSTANTE_M
            mr_dot = mx*rx + my*ry
            fator = 1.0/(r**5)
            Bx += fator*(3*mr_dot*rx - mx*(r**2))
            By += fator*(3*mr_dot*ry - my*(r**2))

        Mag = np.sqrt(Bx**2 + By**2)
        
        # Melhor jogada discreta
        min_forca = float('inf')
        melhor_casa = (TAMANHO_TABULEIRO/2, TAMANHO_TABULEIRO/2)
        casas_seguras = []

        for i in range(DIVISOES):
            for j in range(DIVISOES):
                cx = i * CELL_SIZE + CELL_SIZE/2
                cy = j * CELL_SIZE + CELL_SIZE/2
                
                if casa_ocupada(cx, cy): continue
                
                idx_x = min(int(cx / TAMANHO_TABULEIRO * RESOLUCAO), RESOLUCAO-1)
                idx_y = min(int(cy / TAMANHO_TABULEIRO * RESOLUCAO), RESOLUCAO-1)
                
                val_forca = Mag[idx_y, idx_x]
                
                seguro = True
                for bx, by, _ in bolas_existentes:
                    if np.sqrt((cx-bx)**2 + (cy-by)**2) < RAIO_COLISAO:
                        seguro = False; break
                
                if seguro: casas_seguras.append((cx, cy))
                if val_forca < min_forca:
                    min_forca = val_forca
                    melhor_casa = (cx, cy)
    
    mapa_risco = Mag.copy()
    
    return X, Y, Mag, Bx, By, casas_seguras, melhor_casa

# --- INTERFACE ---

def desenhar_interface():
    ax.clear()
    ax.set_facecolor('#330000' if not jogo_ativo else '#000000')
    
    X, Y, Z, Bx, By, locais, melhor = calcular_mapa()
    
    for i in range(DIVISOES + 1):
        pos = i * CELL_SIZE
        ax.axvline(pos, color='white', alpha=0.1, lw=0.5)
        ax.axhline(pos, color='white', alpha=0.1, lw=0.5)

    ax.set_xlim(0, TAMANHO_TABULEIRO)
    ax.set_ylim(0, TAMANHO_TABULEIRO)
    ax.set_aspect('equal')
    
    if bolas_existentes:
        vmin = max(Z.min(), 0.1)
        ax.imshow(Z, extent=(0, TAMANHO_TABULEIRO, 0, TAMANHO_TABULEIRO), 
                  origin='lower', cmap='inferno_r', norm=LogNorm(vmin=vmin, vmax=Z.max()), alpha=0.8)
        
        mag_log = np.log(Z + 1)
        ax.streamplot(X, Y, Bx, By, color=mag_log, cmap='cool', 
                      linewidth=0.8, density=1.0, arrowsize=0.8)

        for i, (bx, by, ang) in enumerate(bolas_existentes):
            destaque = (not jogo_ativo and i == bola_colapsada_idx)
            circ = plt.Circle((bx, by), RAIO_BOLA, color='white', zorder=10, ec='yellow' if destaque else 'black', lw=2 if destaque else 1)
            ax.add_patch(circ)
            zona = plt.Circle((bx, by), RAIO_COLISAO, color='red', fill=False, ls=':', alpha=0.4)
            ax.add_patch(zona)
            dx, dy = np.cos(ang)*RAIO_BOLA*0.8, np.sin(ang)*RAIO_BOLA*0.8
            ax.plot([bx, bx+dx], [by, by+dy], color='red', lw=2, zorder=11)
            ax.plot([bx, bx-dx], [by, by-dy], color='blue', lw=2, zorder=11)

        if locais and jogo_ativo:
            lx, ly = zip(*locais)
            ax.scatter(lx, ly, c='#00ffff', s=15, marker='s', alpha=0.6, label='Casa Segura')

        if jogo_ativo:
            ax.add_patch(plt.Rectangle((melhor[0]-CELL_SIZE/2, melhor[1]-CELL_SIZE/2), 
                                       CELL_SIZE, CELL_SIZE, 
                                       fill=False, edgecolor='#00FF00', lw=2, label='Melhor Casa'))

        if not jogo_ativo:
             ax.text(TAMANHO_TABULEIRO/2, TAMANHO_TABULEIRO/2, 
                    f"GAME OVER!\nColapso na Bola #{bola_colapsada_idx+1}\n(Clique na bola para remover)", 
                    color='red', ha='center', va='center', fontsize=14, fontweight='bold',
                    bbox=dict(facecolor='black', edgecolor='red'))
             
             bx_f, by_f, _ = bolas_existentes[bola_colapsada_idx]
             viz, min_d = None, float('inf')
             for j, (bx2, by2, _) in enumerate(bolas_existentes):
                 if j == bola_colapsada_idx: continue
                 d = np.sqrt((bx_f-bx2)**2 + (by_f-by2)**2)
                 if d < min_d: min_d = d; viz = (bx2, by2)
             if viz: ax.plot([bx_f, viz[0]], [by_f, viz[1]], color='yellow', lw=3, ls='--', zorder=15)

    ax.set_xticks([])
    ax.set_yticks([])
    fig.canvas.draw_idle()

def ao_mover(event):
    # Marcações do cursor desativadas — não faz nada ao mover o mouse
    return

def ao_clicar(event):
    global bolas_existentes, jogo_ativo, bola_colapsada_idx, forca_colapso
    if event.inaxes != ax: return

    # Botão Direito (Reset total ou desfazer)
    if event.button == 3:
        if bolas_existentes:
            bolas_existentes.pop()
            bolas_existentes = relaxar_sistema(bolas_existentes)
            # Reativa o jogo se desfez o erro
            jogo_ativo = True
            bola_colapsada_idx = None
            desenhar_interface()
        return

    # Botão Esquerdo
    if event.button == 1:
        cx, cy, _, _ = snap_to_grid(event.xdata, event.ydata)
        
        # --- MUDANÇA AQUI: LÓGICA DE TOGGLE ---
        # 1. Verifica se já existe bola aqui
        index_remover = -1
        for i, (bx, by, _) in enumerate(bolas_existentes):
            if np.sqrt((cx-bx)**2 + (cy-by)**2) < 0.1:
                index_remover = i
                break
        
        if index_remover != -1:
            # REMOVE A BOLA
            bolas_existentes.pop(index_remover)
            bolas_existentes = relaxar_sistema(bolas_existentes)
            
            # Se removemos uma bola, o sistema pode ter se estabilizado
            # Então limpamos o estado de Game Over
            jogo_ativo = True
            bola_colapsada_idx = None
            
        elif jogo_ativo:
            # ADICIONA BOLA (Só se não tiver game over, ou se a casa estiver vazia)
            bolas_existentes.append((cx, cy, 0.0))
            bolas_existentes = relaxar_sistema(bolas_existentes)
            
            # Verifica se essa nova bola causou colapso
            colapso, idx, forca = verificar_estabilidade(bolas_existentes)
            if colapso:
                jogo_ativo = False
                bola_colapsada_idx = idx
                forca_colapso = forca
        
        desenhar_interface()

# --- SETUP ---
fig, ax = plt.subplots(figsize=(10, 10))
fig.canvas.mpl_connect('button_press_event', ao_clicar)
fig.patch.set_facecolor('#121212')
plt.subplots_adjust(left=0.02, bottom=0.02, right=0.98, top=0.95)

try: plt.get_current_fig_manager().window.state('zoomed')
except: pass

desenhar_interface()
plt.show()
