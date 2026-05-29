wimport modal

app = modal.App("upload-data")
volume = modal.Volume.from_name("qwen-vl-data", create_if_missing=True)

@app.function(volumes={"/data": volume})
def upload(train_bytes: bytes, val_bytes: bytes):
    with open("/data/train_cls.jsonl", "wb") as f:
        f.write(train_bytes)
    with open("/data/val_cls.jsonl", "wb") as f:
        f.write(val_bytes)
    volume.commit()
    print("✓ Өгөгдөл байршууллаа")

@app.local_entrypoint()
def main():
    with open("train_cls.jsonl", "rb") as f:
        train_bytes = f.read()
    with open("val_cls.jsonl", "rb") as f:
        val_bytes = f.read()
    upload.remote(train_bytes, val_bytes)
