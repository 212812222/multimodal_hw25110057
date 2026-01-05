import argparse
from utils.pdf_utils import load_pdf_text
from utils.embedder import get_text_embedding
import chromadb
from chromadb.config import Settings
import os
from utils.image_embedder import encode_image, encode_text
from tqdm import tqdm
from utils.image_captioner import generate_caption
from utils.image_embedder import encode_image, encode_text
from pathlib import Path
# DB_DIR = "vectordb"
# PAPER_DIR = "data/papers"

# client = chromadb.Client(
#     Settings(persist_directory=DB_DIR, anonymized_telemetry=False)
# )
DATA_DIR = Path("./vector_databases")
DATA_DIR.mkdir(exist_ok=True)

CHROMA_PATH = DATA_DIR / "papers_db"
client = chromadb.PersistentClient(path=str(CHROMA_PATH))


collection = client.get_or_create_collection("papers")
# client.delete_collection("images")
image_collection = client.get_or_create_collection("images")
print(type(image_collection))

def add_paper(pdf_path, topics):
    text = load_pdf_text(pdf_path)
    embedding = get_text_embedding(text)

    paper_id = os.path.basename(pdf_path)

    collection.add(
        documents=[text],
        embeddings=[embedding],
        ids=[paper_id],
        metadatas=[{"topics": topics}]
    )

    print(f"✅ 已添加论文: {paper_id}")


def search_paper(query, top_k=2):
    query_emb = get_text_embedding(query)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k
    )

    print("🔍 搜索结果：")
    for i, doc_id in enumerate(results["ids"][0]):
        print(f"{i+1}. {doc_id}")



# def index_images(image_dir="data/images"):
#     for fname in tqdm(os.listdir(image_dir)):
#         if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
#             continue

#         path = os.path.join(image_dir, fname)
#         emb = encode_image(path)

#         image_collection.add(
#             documents=[path],
#             embeddings=[emb],
#             ids=[fname]
#         )

#     print("✅ 图像索引完成")



# def search_image(query, top_k=3):
#     text_emb = encode_text(query)
#     results = image_collection.query(
#         query_embeddings=[text_emb],
#         n_results=top_k
#     )

#     print("🖼 搜图结果：")
#     for i, path in enumerate(results["documents"][0]):
#         print(f"{i+1}. {path}")






def index_images(image_dir="data/images"):
    for fname in os.listdir(image_dir):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg",".webp",".jfif")):
            continue

        path = os.path.join(image_dir, fname)

        # 1️⃣ 生成图像描述
        caption = generate_caption(path)
        print(f"📝 {fname}: {caption}")

        # 2️⃣ CLIP 编码（用 caption）
        # text_emb = encode_text(caption)
        emb = encode_image(path)
        image_collection.add(
            documents=[path],
            embeddings=[emb],
            ids=[fname],
            metadatas=[{"caption": caption}]
        )
        print(image_collection.get())
        # print(f"{image_collection[fname].metadata['caption']}")
    print("✅ 图像 + 描述 已入库")



def search_image(query, top_k=5):
    query_emb = encode_text(query)

    results = image_collection.query(
        query_embeddings=[query_emb],
        n_results=top_k
    )
    print(results)
    print("🖼 搜图结果：")
    for i in range(top_k):
        path = results["documents"][0][i]
        # caption = results["metadatas"][0][i]["caption"]
        # print(results["metadatas"])
        caption = results["metadatas"][0][i]["caption"]
        print(f"{i+1}. {path}")
        print(f"   ↳ 描述: {caption}")






def main():
    parser = argparse.ArgumentParser("Local AI Agent")
    subparsers = parser.add_subparsers(dest="command")

    add_parser = subparsers.add_parser("add_paper")
    add_parser.add_argument("path")
    add_parser.add_argument("--topics", default="")

    search_parser = subparsers.add_parser("search_paper")
    search_parser.add_argument("query")

    img_index_parser = subparsers.add_parser("index_images")
    img_search_parser = subparsers.add_parser("search_image")
    img_search_parser.add_argument("query")

    args = parser.parse_args()

    if args.command == "add_paper":
        add_paper(args.path, args.topics)
    elif args.command == "search_paper":
        search_paper(args.query)
    elif args.command == "index_images":
        index_images()
    elif args.command == "search_image":
        print(f"pp{args.query}")
        search_image(args.query)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()





# img_index_parser = subparsers.add_parser("index_images")

# img_search_parser = subparsers.add_parser("search_image")
# img_search_parser.add_argument("query")








# git+https://github.com/openai/CLIP.git