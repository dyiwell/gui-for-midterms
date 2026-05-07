import os
import cv2
import numpy as np
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
from keras.models import load_model

model = load_model("HorsesOrHumans.keras")
IMAGE_SIZE = (150, 150)
classes = ["Horse", "Human"]
HISTORY_FILE = "prediction_history.txt"

# Colors
BG      = "#EBF5EE"  # Mint Cream
CARD    = "#D8BFAA"  # Desert Sand
ACCENT  = "#BFD1E5"  # Pale Sky
TEXT    = "#2c2c2c"
MUTED   = "#6b6b6b"
WHITE   = "#ffffff"

# ── Load/Save History ─────────────────────────────────────────────────────────
def load_history():
    entries = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) == 3:
                    entries.append({
                        "file": parts[0],
                        "path": parts[1],
                        "prediction": parts[2].split("-")[0].strip(),
                        "confidence": float(parts[2].split("-")[1].replace("%","").strip())
                    })
    return entries

def save_entry(entry):
    with open(HISTORY_FILE, "a") as f:
        f.write(f"{entry['file']}|{entry['path']}|{entry['prediction']} - {entry['confidence']:.2f}%\n")

history_log = load_history()

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_interpretation(confidence):
    if confidence >= 90:
        return "High confidence"
    elif confidence >= 75:
        return "Moderate confidence"
    else:
        return "Low confidence"

def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, IMAGE_SIZE)
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def browse():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
    if path:
        path_var.set(path)
        show_preview(path)

def show_preview(path):
    try:
        img = Image.open(path)
        w, h = img.size
        ratio = min(380 / w, 260 / h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        photo = ctk.CTkImage(img, size=(new_w, new_h))
        img_label.configure(image=photo, text="")
        img_label.image = photo
        upload_box.configure(height=new_h + 20)
    except:
        img_label.configure(text="Could not preview image")

def open_image_from_history(path):
    if not path or not os.path.exists(path):
        win = ctk.CTkToplevel(root)
        win.title("Error")
        win.geometry("320x120")
        win.configure(fg_color=BG)
        ctk.CTkLabel(win, text="Image file no longer exists.",
                     text_color="red", font=("Georgia", 12)).pack(pady=40)
        return

    win = ctk.CTkToplevel(root)
    win.title(os.path.basename(path))
    win.configure(fg_color=BG)

    img = Image.open(path)
    w, h = img.size
    ratio = min(500 / w, 420 / h)
    new_w, new_h = int(w * ratio), int(h * ratio)
    win.geometry(f"{new_w + 40}x{new_h + 40}")
    img = img.resize((new_w, new_h), Image.LANCZOS)
    photo = ctk.CTkImage(img, size=(new_w, new_h))
    lbl = ctk.CTkLabel(win, image=photo, text="")
    lbl.image = photo
    lbl.pack(padx=20, pady=20)

def predict():
    path = path_var.get().strip()
    if not path:
        status_label.configure(text="Please select or type an image path.")
        return

    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)

    status_label.configure(text="Processing...")
    root.update()

    processed = preprocess_image(path)
    if processed is None:
        status_label.configure(text="Error: Could not load image.")
        return

    prediction = model.predict(processed, verbose=0)
    label = classes[np.argmax(prediction)]
    confidence = np.max(prediction) * 100
    interpretation = get_interpretation(confidence)
    filename = os.path.basename(path)

    file_val.configure(text=filename)
    pred_val.configure(text=label, text_color="#4a7fa5")
    conf_val.configure(text=f"{confidence:.2f}%", text_color=TEXT)
    interp_val.configure(
        text=interpretation,
        text_color="#5a8a5a" if confidence >= 75 else "#b8860b"
    )

    result_frame.pack(fill="x", pady=(12, 0))
    status_label.configure(text="")

    entry = {
        "file": filename,
        "path": path,
        "prediction": label,
        "confidence": confidence
    }
    history_log.append(entry)
    save_entry(entry)
    refresh_history()
    show_preview(path)

def switch_tab(tab):
    if tab == "predict":
        predict_content.pack(fill="both", expand=True)
        history_content.pack_forget()
        tab_predict.configure(fg_color=ACCENT, text_color=TEXT)
        tab_history.configure(fg_color=CARD, text_color=MUTED)
    else:
        history_content.pack(fill="both", expand=True)
        predict_content.pack_forget()
        tab_history.configure(fg_color=ACCENT, text_color=TEXT)
        tab_predict.configure(fg_color=CARD, text_color=MUTED)
        refresh_history()

def refresh_history():
    for widget in history_list.winfo_children():
        widget.destroy()
    if not history_log:
        ctk.CTkLabel(history_list, text="No predictions yet.",
                     text_color=MUTED, font=("Georgia", 12)).pack(pady=12)
        return
    for entry in reversed(history_log):
        row = ctk.CTkFrame(history_list, fg_color=WHITE, corner_radius=10)
        row.pack(fill="x", pady=4)

        file_btn = ctk.CTkButton(
            row,
            text=entry["file"],
            font=("Courier", 11),
            text_color=TEXT,
            fg_color="transparent",
            hover_color=ACCENT,
            anchor="w",
            command=lambda p=entry.get("path", ""): open_image_from_history(p)
        )
        file_btn.pack(side="left", padx=6, pady=8)

        ctk.CTkLabel(
            row,
            text=f"{entry['prediction']} - {entry['confidence']:.2f}%",
            font=("Georgia", 11),
            text_color="#4a7fa5"
        ).pack(side="right", padx=12)

# ── App Setup ─────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

root = ctk.CTk()
root.title("Horse & Human Classifier")
root.geometry("520x800")
root.resizable(False, False)
root.configure(fg_color=BG)

# ── Header ────────────────────────────────────────────────────────────────────
header = ctk.CTkFrame(root, fg_color=BG, corner_radius=0)
header.pack(fill="x", padx=28, pady=(24, 0))

ctk.CTkLabel(header, text="Deep Learning  |  CNN", font=("Georgia", 10),
             text_color=MUTED).pack(anchor="w")
ctk.CTkLabel(header, text="Horse & Human Classifier", font=("Georgia", 24, "bold"),
             text_color=TEXT).pack(anchor="w")
ctk.CTkLabel(header, text="Upload an image to classify it as a horse or human",
             font=("Georgia", 11), text_color=MUTED).pack(anchor="w")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_bar = ctk.CTkFrame(root, fg_color=BG, corner_radius=0)
tab_bar.pack(fill="x", padx=28, pady=(16, 0))

tab_predict = ctk.CTkButton(tab_bar, text="Predict Image", fg_color=ACCENT,
                             text_color=TEXT, corner_radius=10, height=34,
                             font=("Georgia", 11),
                             command=lambda: switch_tab("predict"))
tab_predict.pack(side="left", padx=(0, 8))

tab_history = ctk.CTkButton(tab_bar, text="History", fg_color=CARD,
                              text_color=MUTED, corner_radius=10, height=34,
                              font=("Georgia", 11),
                              command=lambda: switch_tab("history"))
tab_history.pack(side="left")

# ── Main Content ──────────────────────────────────────────────────────────────
content = ctk.CTkFrame(root, fg_color=BG, corner_radius=0)
content.pack(fill="both", expand=True, padx=28, pady=14)

# ── Predict Tab ───────────────────────────────────────────────────────────────
predict_content = ctk.CTkFrame(content, fg_color="transparent")
predict_content.pack(fill="both", expand=True)

upload_box = ctk.CTkFrame(predict_content, fg_color=WHITE, corner_radius=14,
                           border_width=1, border_color=CARD)
upload_box.pack(fill="x", pady=(0, 12))

img_label = ctk.CTkLabel(upload_box,
                          text="Click to browse an image\nSupports .png  .jpg  .jpeg",
                          font=("Georgia", 12), text_color=MUTED,
                          width=380, height=220)
img_label.pack(pady=14, padx=14)

upload_box.bind("<Button-1>", lambda e: browse())
img_label.bind("<Button-1>", lambda e: browse())

row_frame = ctk.CTkFrame(predict_content, fg_color="transparent")
row_frame.pack(fill="x", pady=(0, 6))

path_var = ctk.StringVar()
path_entry = ctk.CTkEntry(row_frame, textvariable=path_var,
                           placeholder_text="or type filename: man.png",
                           font=("Courier", 11), fg_color=WHITE,
                           text_color=TEXT, border_color=CARD, height=38)
path_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

ctk.CTkButton(row_frame, text="Predict", fg_color=ACCENT, text_color=TEXT,
              font=("Georgia", 12, "bold"), width=90, height=38,
              corner_radius=10, hover_color=CARD,
              command=predict).pack(side="right")

status_label = ctk.CTkLabel(predict_content, text="", font=("Georgia", 10),
                             text_color=MUTED)
status_label.pack()

result_frame = ctk.CTkFrame(predict_content, fg_color=CARD, corner_radius=14)

ctk.CTkLabel(result_frame, text="Prediction Result", font=("Georgia", 12, "bold"),
             text_color=TEXT).pack(anchor="w", padx=16, pady=(12, 4))

def make_row(parent, key):
    row = ctk.CTkFrame(parent, fg_color="transparent")
    row.pack(fill="x", padx=16, pady=3)
    ctk.CTkLabel(row, text=key, font=("Georgia", 11), text_color=MUTED,
                 width=120, anchor="w").pack(side="left")
    val = ctk.CTkLabel(row, text="-", font=("Georgia", 12),
                       text_color=TEXT, anchor="w")
    val.pack(side="left")
    return val

file_val   = make_row(result_frame, "File Name")
pred_val   = make_row(result_frame, "Prediction")
conf_val   = make_row(result_frame, "Confidence")
interp_val = make_row(result_frame, "Interpretation")

ctk.CTkFrame(result_frame, fg_color="transparent", height=12).pack()

# ── History Tab ───────────────────────────────────────────────────────────────
history_content = ctk.CTkFrame(content, fg_color="transparent")

ctk.CTkLabel(history_content, text="Recent Predictions",
             font=("Georgia", 14, "bold"), text_color=TEXT).pack(anchor="w", pady=(0, 10))

history_list = ctk.CTkScrollableFrame(history_content, fg_color=WHITE,
                                       corner_radius=14, border_width=1,
                                       border_color=CARD)
history_list.pack(fill="both", expand=True)

# ── Run ───────────────────────────────────────────────────────────────────────
switch_tab("predict")
root.mainloop()