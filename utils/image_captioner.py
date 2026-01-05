# import torch
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForCausalLM

# device = "cuda" if torch.cuda.is_available() else "cpu"

# model_id = "microsoft/Florence-2-base"

# processor = AutoProcessor.from_pretrained(model_id)
# model = AutoModelForCausalLM.from_pretrained(
#     model_id,
#     torch_dtype=torch.float16 if device == "cuda" else torch.float32,

# ).to(device)


# def generate_caption(image_path: str) -> str:
#     image = Image.open(image_path).convert("RGB")

#     inputs = processor(
#         images=image,
#         text="Describe the image",
#         return_tensors="pt"
#     ).to(device)

#     with torch.no_grad():
#         generated_ids = model.generate(
#             **inputs,
#             max_new_tokens=50
#         )

#     caption = processor.batch_decode(
#         generated_ids,
#         skip_special_tokens=True
#     )[0]

#     return caption



# import torch
# from PIL import Image
# from transformers import AutoProcessor, AutoModelForCausalLM
# import os

# # 设置环境变量
# os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = 'true'

# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Using device: {device}")

# model_id = "/opt/data/private/lzj/local_ai_agent/models/Florence-2-base"

# def load_model():
#     """加载模型，处理可能的错误"""
#     try:
#         processor = AutoProcessor.from_pretrained(
#             model_id,
#             trust_remote_code=True
#         )
        
#         model = AutoModelForCausalLM.from_pretrained(
#             model_id,
#             torch_dtype=torch.float16 if device == "cuda" else torch.float32,
#             trust_remote_code=True,
#             device_map="auto" if device == "cuda" else None,
#             attn_implementation="eager"  # 避免 flash_attn 问题
#         )
        
#         if device == "cuda":
#             model = model.cuda()
#         else:
#             model = model.cpu()
            
#         return processor, model
#     except Exception as e:
#         print(f"Error loading Florence-2 model: {e}")
#         print("Falling back to simpler model...")
#         return None, None

# processor, model = load_model()

# def generate_caption(image_path: str) -> str:
#     if model is None or processor is None:
#         return "Model not available"
    
#     try:
#         image = Image.open(image_path).convert("RGB")
        
#         # Florence-2 需要特定的 prompt 格式
#         # 使用 <CAPTION> 作为 prompt
#         prompt = "<CAPTION>"
        
#         inputs = processor(
#             text=prompt,
#             images=image,
#             return_tensors="pt"
#         ).to(device)
        
#         with torch.no_grad():
#             generated_ids = model.generate(
#                 input_ids=inputs["input_ids"],
#                 pixel_values=inputs["pixel_values"],
#                 max_new_tokens=100,
#                 num_beams=3,
#                 do_sample=False,
#                 temperature=0.7
#             )
        
#         caption = processor.batch_decode(
#             generated_ids,
#             skip_special_tokens=True
#         )[0]
        
#         # 提取 <CAPTION> 之后的内容
#         if "<CAPTION>" in caption:
#             caption = caption.split("<CAPTION>")[-1].strip()
#         if "<OCR>" in caption:
#             caption = caption.split("<OCR>")[0].strip()
        
#         return caption
        
#     except Exception as e:
#         print(f"Error generating caption: {e}")
#         return f"Error: {str(e)}"

# # 测试代码
# if __name__ == "__main__":
#     # 测试
#     test_image = "/opt/data/private/lzj/local_ai_agent/202108.JPG"
#     if os.path.exists(test_image):
#         caption = generate_caption(test_image)
#         print(f"Caption: {caption}")
#     else:
#         # 创建测试图像
#         from PIL import Image, ImageDraw
#         img = Image.new('RGB', (300, 200), color='white')
#         d = ImageDraw.Draw(img)
#         d.rectangle([50, 50, 250, 150], outline='black', width=2)
#         d.text((100, 100), "Test Figure", fill='black')
#         img.save(test_image)
        
#         caption = generate_caption(test_image)
#         print(f"Generated caption: {caption}")





import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import os

# 关闭 transformers 的 advisory warning
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = 'true'

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 推荐：BLIP-2 FLAN-T5 XL（稳定、效果好）
model_id = "/opt/data/private/liuzj/liuzj/VideoLLaMA3/temp14/blip2-flan-t5-xl"
# 如果你是第一次用，也可以直接用官方：
# model_id = "Salesforce/blip2-flan-t5-xl"

def load_model():
    """加载 BLIP-2 模型"""
    try:
        processor = Blip2Processor.from_pretrained(model_id)

        model = Blip2ForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )

        model.eval()
        return processor, model

    except Exception as e:
        print(f"Error loading BLIP-2 model: {e}")
        return None, None


processor, model = load_model()


def generate_caption(image_path: str) -> str:
    if model is None or processor is None:
        return "Model not available"

    # try:
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        text = "A detailed caption of the image:",
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=5,
            do_sample=False
        )

    caption = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0].strip()

    return caption

    # except Exception as e:
    #     print(f"Error generating caption: {e}")
    #     return f"Error: {str(e)}"


# 测试代码
if __name__ == "__main__":
    test_image = "/opt/data/private/liuzj/liuzj/VideoLLaMA3/temp14/local_ai_agent/202108.JPG"

    if not os.path.exists(test_image):
        from PIL import ImageDraw
        img = Image.new("RGB", (300, 200), color="white")
        d = ImageDraw.Draw(img)
        d.rectangle([50, 50, 250, 150], outline="black", width=2)
        d.text((90, 90), "Test Figure", fill="black")
        img.save(test_image)

    caption = generate_caption(test_image)
    print(f"Caption: {caption}")
