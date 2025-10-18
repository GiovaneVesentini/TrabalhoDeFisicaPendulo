import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os

VIDEO_PATH = r'C:\arquivos.c\Pendulo\pendulov.mp4'
OUTPUT_CSV = 'dados_pendulo.csv' 

MASSA_KG = 0.180      #kg
ERRO_MASSA_KG = 0.0001 #kg

OBJETO_COR_HSV = [
    (0, 0, 5),        # Limite baixo
    (179, 255, 30)    # Limite alto
] 

def extrair_posicao_pendulo(video_path, lower_hsv, upper_hsv, output_csv):
   
    if not os.path.exists(video_path):
        print(f"Erro: caminho não encontrado '{video_path}' ")
        return None, None, None
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Não foi possível abrir o arquivo de vídeo '{video_path}'.")
        return None, None, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    dados = []
    frame_num = 0

    print(f"Iniciando rastreamento de vídeo: {video_path}. FPS: {fps:.2f}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        posicao_x, posicao_y = None, None
        
        if len(contours) > 0:
            c = max(contours, key=cv2.contourArea)
            M = cv2.moments(c)
            if M["m00"] > 100: 
                posicao_x = int(M["m10"] / M["m00"])
                posicao_y = int(M["m01"] / M["m00"])

                cv2.circle(frame, (posicao_x, posicao_y), 5, (0, 255, 0), -1)
        
        if posicao_x is not None:
            tempo_s = frame_num / fps
            dados.append([frame_num, tempo_s, posicao_x, posicao_y])

        cv2.imshow("Rastreamento do Pendulo (Pressione 'q' para sair)", frame)
        
        frame_num += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    if dados:
        dados_np = np.array(dados)
        np.savetxt(output_csv, dados_np, delimiter=',', 
                   header='frame,tempo_s,posicao_x,posicao_y', comments='')
        print(f"\nExtração concluída. {len(dados)} pontos salvos em '{output_csv}'.")
        return dados_np[:, 1], dados_np[:, 2], dados_np[:, 3]
    else:
        print("\nNenhum dado de posição")
        return None, None, None


def oha_func(t, A, b, omega, phi, C):
    """Modelo do Oscilador Harmônico Amortecido (OHA): X(t) = A * exp(-beta * t) * cos(omega * t + phi) + C.
    O parâmetro 'b' o  coef de amortecimento."""
    return A * np.exp(-b * t) * np.cos(omega * t + phi) + C

def main():
    print("\n Entrada")
    print(f"Massa ({MASSA_KG:.4f} +/- {ERRO_MASSA_KG:.4f}) kg")
    print("-" * 35)

    T, X_pixels, Y_pixels = extrair_posicao_pendulo(VIDEO_PATH, *OBJETO_COR_HSV, OUTPUT_CSV)

    if T is None:
        print("\n[Simulação] Extração falhou. Usando dados simulados.")
        L_simulado = 0.59
        g = 9.81
        omega_0_simulado = np.sqrt(g / L_simulado)
        T = np.linspace(0, 30, 30 * 30)
        X_pixels = 120 * np.exp(-0.02 * T) * np.cos(omega_0_simulado * T + 0.0) + 500
        Y_pixels = 700 + 5 * np.sin(omega_0_simulado * T / 15)
        if T is None or X_pixels is None: return
    
    X = X_pixels - np.mean(X_pixels) 

    try:
        # Estimativas Iniciais
        A_est = np.max(X)
        C_est = np.mean(X)
        
        picos_indices = np.where((X[1:-1] > X[:-2]) & (X[1:-1] > X[2:]))[0] + 1
        if len(picos_indices) >= 2:
            T_obs_est = T[picos_indices[1]] - T[picos_indices[0]]
            omega_est = 2 * np.pi / T_obs_est
        else:
            omega_est = np.sqrt(9.81 / 0.59) 

        p0_estimativa = [A_est, 0.02, omega_est, 0.0, C_est] 

        params, cov = curve_fit(oha_func, T, X, p0=p0_estimativa)
        A_fit, b_fit, omega_fit, phi_fit, C_fit = params
        erros = np.sqrt(np.diag(cov))
        erro_A, erro_b, erro_omega, erro_phi, erro_C = erros

        print("\n--- Resultados do Ajuste OHA (Ajuste da Curva) ---")
        print(f"Amplitude (A):       ({A_fit:.3f} +/- {erro_A:.3f}) pixels")
        print(f"Fator de Amort. (β): ({b_fit:.5f} +/- {erro_b:.5f}) s^-1") 
        print(f"Frequência Ang. (ω): ({omega_fit:.3f} +/- {erro_omega:.3f}) rad/s")

        # Fator de qualidade
        Q = omega_fit / (2 * b_fit)
        erro_Q = np.sqrt(
            (1 / (2 * b_fit) * erro_omega)**2 + 
            (-omega_fit / (2 * b_fit**2) * erro_b)**2
        )
        print(f"\nFator de Qualidade (Q): ({Q:.1f} +/- {erro_Q:.1f})")
        
        # coeficiente viscoso pela massa
        # R = 2 * m * beta
        R_fit = 2 * MASSA_KG * b_fit

        # Propagação do Erro
        erro_R_relativo = np.sqrt(
            (ERRO_MASSA_KG / MASSA_KG)**2 + 
            (erro_b / b_fit)**2
        )
        erro_R = R_fit * erro_R_relativo

        print("\nResultados de Dinâmica")
        print(f"Coeficiente de Amortecimento Viscoso (R): ({R_fit:.5f} +/- {erro_R:.5f}) N·s/m")

        # Grafico
        t_fit = np.linspace(T.min(), T.max(), 500)
        x_fit = oha_func(t_fit, *params)
        
        plt.figure(figsize=(12, 6))
        plt.plot(T, X, 'b.', alpha=0.5, label='Dados Experimentais (X vs t)')
        plt.plot(t_fit, x_fit, 'r-', linewidth=2, label=f'Ajuste OHA\n$x(t) = {A_fit:.1f}e^{{-{b_fit:.3f}t}}\\cos({omega_fit:.3f}t + {phi_fit:.2f})$')
        plt.title('Análise do Oscilador Harmônico Amortecido (Pêndulo)')
        plt.xlabel('Tempo (s)')
        plt.ylabel('Deslocamento Horizontal Centralizado (pixels)')
        plt.grid(True, linestyle='--')
        plt.legend()
        plt.show()
        
    except RuntimeError:
        print("\n--- Erro: Não foi possível realizar o ajuste OHA. ---")
    except Exception as e:
        print(f"\n--- Erro  {e} ---")

if __name__ == "__main__":
    main()