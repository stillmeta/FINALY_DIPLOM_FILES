import modal

vol = modal.Volume.from_name("qwen-vl-data")
app = modal.App()

@app.function(
    volumes={"/data": vol},
    image=modal.Image.debian_slim().pip_install("huggingface_hub"),
)
def push():
    from huggingface_hub import HfApi
    
    TOKEN = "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"  # ← жинхэнэ token оруулна
    api = HfApi(token=TOKEN)
    
    # Repo үүсгэх
    api.create_repo(
        repo_id="stillmeta/fight-video-qlora2",
        repo_type="model",
        exist_ok=True,
    )
    
    # Upload
    api.upload_folder(
        folder_path="/data/checkpoints/adapter",
        repo_id="stillmeta/fight-video-qlora2",
        repo_type="model",
    )
    print("✓ Upload дууслаа")

@app.local_entrypoint()
def main():
    push.remote()
