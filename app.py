"""
Gradio Web Arayüzü - Beyin Tümörü Sınıflandırma
"""

import os
import numpy as np
from PIL import Image
import gradio as gr
from tensorflow import keras
import config

# Global model değişkeni
model = None

def load_model(model_path="models/best_model.h5"):
    """Modeli yükle"""
    global model
    if os.path.exists(model_path):
        try:
            model = keras.models.load_model(model_path)
            return f"✓ Model yüklendi: {model_path}"
        except Exception as e:
            return f"✗ Model yüklenemedi: {str(e)}"
    else:
        return f"✗ Model dosyası bulunamadı: {model_path}"

def preprocess_image(image):
    """Görüntüyü ön işleme"""
    image = Image.fromarray(image).convert('RGB')
    image = image.resize((config.IMG_WIDTH, config.IMG_HEIGHT))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(image):
    """Görüntü için tahmin yap"""
    global model
    
    if model is None:
        return "Lütfen önce model yüklenmesini bekleyin..."
    
    try:
        # Görüntüyü hazırla
        img_array = preprocess_image(image)
        
        # Tahmin yap
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx] * 100
        
        # Sonuçları formatla
        result = f"""
        **Tahmin Sonucu:**
        
        **Sınıf:** {config.CLASS_NAMES_TR[predicted_class_idx]}
        **Güven Oranı:** %{confidence:.2f}
        
        **Tüm Sınıf Olasılıkları:**
        - İyi Huylu: %{predictions[0][0]*100:.2f}
        - Kötü Huylu: %{predictions[0][1]*100:.2f}
        """
        
        return result
        
    except Exception as e:
        return f"Hata oluştu: {str(e)}"

def create_interface():
    """Gradio arayüzünü oluştur"""
    
    with gr.Blocks(theme=gr.themes.Soft(), title="Beyin Tümörü Sınıflandırma") as demo:
        gr.Markdown("""
        # 🧠 Beyin MRI Görüntülerinden Tümör Sınıflandırma
        
        Bu uygulama, beyin MRI görüntülerinden benign (iyi huylu) ve malign (kötü huylu) tümörleri 
        otomatik olarak sınıflandırır.
        
        **Kullanım:**
        1. Modeli yükleyin (eğer daha önce yüklenmediyse)
        2. Görüntü yükleyin veya kameradan çekin
        3. "Tahmin Yap" butonuna tıklayın
        """)
        
        with gr.Row():
            with gr.Column():
                # Model yükleme
                gr.Markdown("### 1. Model Yükleme")
                model_path_input = gr.Textbox(
                    label="Model Dosya Yolu",
                    value="models/best_model.h5",
                    placeholder="models/best_model.h5"
                )
                load_btn = gr.Button("Modeli Yükle", variant="primary")
                model_status = gr.Textbox(label="Model Durumu", interactive=False)
                
                # Görüntü yükleme
                gr.Markdown("### 2. Görüntü Yükleme")
                image_input = gr.Image(
                    label="MRI Görüntüsü",
                    type="numpy",
                    height=300
                )
                predict_btn = gr.Button("Tahmin Yap", variant="primary", size="lg")
            
            with gr.Column():
                # Sonuçlar
                gr.Markdown("### 3. Tahmin Sonuçları")
                output = gr.Markdown()
                
                # Bilgilendirme
                gr.Markdown("""
                ### 📋 Bilgi
                
                **Sınıflar:**
                - **İyi Huylu (Benign):** Tümör genellikle yavaş büyür ve yayılmaz
                - **Kötü Huylu (Malignant):** Tümör hızlı büyüyebilir ve yayılabilir
                
                **Not:** Bu uygulama sadece eğitim amaçlıdır. Gerçek tıbbi teşhis için 
                mutlaka bir doktora başvurunuz.
                """)
        
        # Event handlers
        load_btn.click(
            fn=load_model,
            inputs=[model_path_input],
            outputs=[model_status]
        )
        
        predict_btn.click(
            fn=predict,
            inputs=[image_input],
            outputs=[output]
        )
        
        # Örnekler
        gr.Markdown("### 📁 Örnek Görüntüler")
        gr.Examples(
            examples=[],
            inputs=[image_input]
        )
    
    return demo

def main():
    """Ana fonksiyon"""
    print("Gradio arayüzü başlatılıyor...")
    
    # Varsayılan modeli yükle
    load_model()
    
    # Arayüzü oluştur ve başlat
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )

if __name__ == "__main__":
    main()
