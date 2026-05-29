import re

with open("single_inference.py", "r", encoding="utf-8") as f:
    content = f.read()

old = '"Эдгээр видео кадруудыг шинжилж, хүчирхийллийн тайлан бичнэ үү."'
new = '"Дээрх видео кадруудад хүчирхийлэл байгаа эсэхийг тодорхойлж, заавал ШОШГО, ИТГЭЛЦЭЛ, АЖИГЛАСАН СУБЪЕКТҮҮД, АЖИГЛАСАН ҮЙЛДЛҮҮД, ҮЙЛ ЯВДЛЫН ЯВЦ, НОТЛОХ БАРИМТ, ТОВЧ ДҮГНЭЛТ, ЗӨВЛӨМЖ гэсэн бүх хэсгийг бөглөн бичнэ үү."'

content = content.replace(old, new)

with open("single_inference.py", "w", encoding="utf-8") as f:
    f.write(content)

print("✓ Prompt засагдлаа")
