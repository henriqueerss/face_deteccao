# INSTALANDO APLICAÇÃO
# pip install opencv-python

import cv2
import sys
import os

def face_detection(in_name=None):
    # 1) Fonte do nome da imagem: parâmetro da função OU sys.argv
    if in_name is None:
        if len(sys.argv) < 2:
            print("Uso: python seu_script.py <imagem.jpg|png>")
            sys.exit(1)
        in_name = sys.argv[1]

    # 2) Verificando formato da imagem
    valid_exts = (".jpg", ".jpeg", ".png")
    if not in_name.lower().endswith(valid_exts):
        print(f"Formato não suportado. Aceitos: {', '.join(valid_exts)}")
        sys.exit(1)

    # 3) Carregando a imagem
    img = cv2.imread(in_name)
    if img is None:
        print(f"Não foi possível abrir a imagem: {in_name}")
        sys.exit(1)

    # 4) Exibindo imagem original
    cv2.imshow("Imagem original", img)
    print("Pressione qualquer tecla para continuar...")
    cv2.waitKey(0)

    # ---------------------------------------------------
    # PROCESSANDO IMAGEM

    # 5) Pré-processamento: tons de cinza
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Pré-processamento (tons de cinza)", gray)
    print("Pressione qualquer tecla para continuar...")
    cv2.waitKey(0)

    # 6) Classificador Haar para detecção de rosto
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        print("Falha ao carregar classificador Haar.")
        sys.exit(1)

    # 7) Detecção de rostos (parâmetros conservadores)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    print(f"Rostos detectados: {len(faces)}")

    # 8) Marcação dos rostos encontrados
    stroke = (0, 255, 0)  # BGR: verde
    for (x, y, w, h) in faces:
        cx, cy = x + w // 2, y + h // 2
        r = int(0.6 * max(w, h))
        cv2.circle(img, (cx, cy), r // 2, stroke, thickness=2, lineType=cv2.LINE_AA)

    if len(faces) == 0:
        print("Nenhum rosto detectado.")

    # ---------------------------------------------------

    # 9) Exibindo resultado final
    cv2.imshow("Rostos detectados", img)
    print("Pressione qualquer tecla para fechar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 10) Salvando resultado ao lado da imagem original
    base, ext = os.path.splitext(in_name)
    out_name = f"{base}_faces{ext}"
    if cv2.imwrite(out_name, img):
        print(f"Resultado salvo em: {out_name}")
    else:
        print("Não foi possível salvar a imagem de saída.")

if __name__ == "__main__":
    # Modo 1: chamar por parâmetro da função (descomente para testar direto)
    # face_detection("face.jpg")

    # Modo 2: usar argumentos do terminal (sys.argv)
    # Ex.: python seu_script.py face.jpg
    face_detection()
# Fim do código
# ---------------------------------------------------