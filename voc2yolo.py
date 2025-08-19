import os
import xml.etree.ElementTree as ET
import shutil

# Mapping class -> id
classes = {"fire": 0}

# Thư mục chứa XML và ảnh
xml_dir = "validation/annotations"   # nơi có .xml
img_dir = "validation/images"        # nơi có ảnh .jpg

# Thư mục output YOLO format
output_img_dir = "datasets/fire_person/images/validation"
output_lbl_dir = "datasets/fire_person/labels/validation"

os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_lbl_dir, exist_ok=True)

for file in os.listdir(xml_dir):
    if not file.endswith(".xml"):
        continue

    xml_path = os.path.join(xml_dir, file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    image_name = root.find("filename").text
    image_path = os.path.join(img_dir, image_name)

    txt_name = os.path.splitext(image_name)[0] + ".txt"
    txt_path = os.path.join(output_lbl_dir, txt_name)

    with open(txt_path, "w") as f:
        for obj in root.findall("object"):
            cls = obj.find("name").text
            if cls not in classes:
                continue
            cls_id = classes[cls]

            xmlbox = obj.find("bndbox")
            xmin = int(xmlbox.find("xmin").text)
            ymin = int(xmlbox.find("ymin").text)
            xmax = int(xmlbox.find("xmax").text)
            ymax = int(xmlbox.find("ymax").text)

            # Chuyển sang YOLO format
            x_center = (xmin + xmax) / 2 / w
            y_center = (ymin + ymax) / 2 / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h

            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}\n")

    # Copy ảnh sang thư mục images/train
    if os.path.exists(image_path):
        shutil.copy(image_path, os.path.join(output_img_dir, image_name))

print("✅ Đã chuyển đổi xong XML → YOLO .txt")
