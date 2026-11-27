import os, numpy as np, tensorflow as tf, gradio as gr
from classes import classes

model = tf.keras.models.load_model('models/model.keras')
IMG = 128

def predict(img):
    img = np.array(img.convert('RGB') if hasattr(img, 'convert') else img)[..., :3]
    img = tf.image.resize(img, (IMG, IMG)).numpy()
    p = model.predict(img[None], verbose=0)[0]
    if p.max() < 0.60:
        return {"Unknown / not in dataset": 1.0}
    top = np.argsort(p)[-3:][::-1]
    return {classes[i]: float(p[i]) for i in top}

examples = [f"demo_images/{f}" for f in sorted(os.listdir('demo_images'))]
gr.Interface(predict, gr.Image(type='numpy'), gr.Label(num_top_classes=3),
             title="Traffic Sign Recognition", examples=examples).launch()