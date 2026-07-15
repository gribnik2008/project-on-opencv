import cv2
import os
import pytesseract
import time
import numpy as np

# 1. Tesseract setup
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# 2. Output directory
out_dir = r'D:\VSpython\project_with_vb\project_with_vb\PLATES'
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

to_let = {'0': 'O', '8': 'B', '4': 'A', '5': 'E'}
to_dig = {'O': '0', 'B': '8', 'A': '4', 'E': '5', 'S': '5'}
CHARS = '0123456789ABCEHKMOPTYX'

def apply_gost(text):
    res = list(text.replace(" ", "").upper())
    if len(res) < 6:
        return "".join(res)
    for i in range(len(res)):
        if i == 0 or i == 4 or i == 5:
            if res[i].isdigit():
                res[i] = to_let.get(res[i], 'A')
        elif i == 1 or i == 2 or i == 3 or i >= 6:
            if res[i].isalpha():
                res[i] = to_dig.get(res[i], '0')
    return "".join(res)

def get_file_date(filepath):
    try:
        t = os.path.getctime(filepath)
        return time.strftime("%d.%m.%Y %H:%M:%S", time.localtime(t))
    except:
        return time.strftime("%d.%m.%Y %H:%M:%S", time.localtime())

# Load cascade
xml = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
cascade = cv2.CascadeClassifier(xml)

cap = cv2.VideoCapture(0)
last_saved_plate = ""
last_save_time = 0

print("System started. Maximum detection mode active...")

while True:
    success, img = cap.read()
    if not success:
        print("Error: Camera frame not received!")
        break

    img_clean = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Ищем номера. Если нужно ловить совсем издалека (мелкие рамки), 
    # можно уменьшить minNeighbors до 1 или 2, и scaleFactor до 1.02
    plates = cascade.detectMultiScale(gray, 1.05, 2)

    for (x, y, w, h) in plates:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        roi = img_clean[max(0, y-10):y+h+10, max(0, x-10):x+w+10]
        if roi.size == 0:
            continue

        # Предобработка картинки
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_res = cv2.resize(roi_gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        roi_bin = cv2.adaptiveThreshold(roi_res, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        kernel = np.ones((2, 2), np.uint8)
        roi_final = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, kernel)

        # OCR
        custom_config = f'-c tessedit_char_whitelist={CHARS} --psm 7'
        data = pytesseract.image_to_data(roi_final, config=custom_config, output_type=pytesseract.Output.DICT)

        raw, conf = "", 0
        for i in range(len(data['text'])):
            if data['text'][i].strip():
                raw = data['text'][i]
                conf = int(data['conf'][i])

        final = apply_gost(raw)
        curr_time = time.time()

        print(f"-> Detection. Raw: '{raw}' | Final: '{final}' | Conf: {conf}%")

        # ИЗМЕНЕНО: Задержка 1.5 секунды между кадрами, чтобы не спамить дубликатами слишком быстро
        if final != last_saved_plate or (curr_time - last_save_time > 1.5):
            unique_id = int(curr_time)
            
            # Если текст пустой, даем базовое имя файлу
            clean_name = "".join(x for x in final if x.isalnum())
            if not clean_name:
                clean_name = "undetected"

            # ИЗМЕНЕНО: Полная защита от коротких строк. Наполняем шаблоны символами '?' 
            # в зависимости от того, сколько букв/цифр реально смог распознать Tesseract.
            reg_number = final[1:4] if len(final) >= 4 else (final[1:] + "?" * (4 - len(final)))
            if len(reg_number) < 3:
                reg_number = reg_number + "?" * (3 - len(reg_number))

            char_0 = final[0] if len(final) >= 1 else "?"
            char_4 = final[4] if len(final) >= 5 else "?"
            char_5 = final[5] if len(final) >= 6 else "?"
            num_series = char_0 + char_4 + char_5
            
            region_code = final[6:] if len(final) >= 7 else "??"
            if not region_code:
                region_code = "??"

            full_plate = f"{char_0}{reg_number}{char_4}{char_5} {region_code}"

            img_path = os.path.join(out_dir, f"crop_{clean_name}_{unique_id}.jpg")
            txt_path = os.path.join(out_dir, f"plate_{clean_name}_{unique_id}.txt")

            try:
                is_success, im_buf = cv2.imencode('.jpg', roi)
                if is_success:
                    im_buf.tofile(img_path)
                    f_date = get_file_date(img_path)
                    
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(f"\u0420\u0435\u0433\u0438\u0441\u0442\u0440\u0430\u0446\u0438\u043e\u043d\u043d\u044b\u0439 \u043d\u043e\u043c\u0435\u0440: {reg_number}\n")
                        f.write(f"\u0421\u0435\u0440\u0438\u044f \u043d\u043e\u043c\u0435\u0440\u0430: {num_series}\n")
                        f.write(f"\u041a\u043e\u0434 \u0440\u0435\u0433\u0438\u043e\u043d\u0430: {region_code}\n")
                        f.write(f"\u041f\u043e\u043b\u043d\u044b\u0439 \u0440\u043e\u0441\u0441\u0438\u0439\u0441\u043a\u0438\u0439 \u043d\u043e\u043c\u0435\u0440: {full_plate}\n")
                        f.write(f"\u0414\u0430\u0442\u0430 \u0444\u0438\u043a\u0441\u0430\u0446\u0438\u0438: {f_date}\n")
                    
                    print(f"!!! FILE SAVED: {img_path}")
                    last_saved_plate = final
                    last_save_time = curr_time
            except Exception as save_error:
                print(f"Save error: {save_error}")

    cv2.imshow("Recognition Window", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()







