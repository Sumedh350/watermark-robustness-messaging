# Download ~150 Lorem Picsum photos (Unsplash-licensed, free to use), resize to 512x512 PNG.
import io, requests
from PIL import Image
from tqdm import tqdm
N = 150
out = "data/original"
n = 0
for i in tqdm(range(0, 400)):
    if n >= N: break
    try:
        r = requests.get(f"https://picsum.photos/id/{i}/1024/1024", timeout=30)
        if r.status_code != 200: continue
        im = Image.open(io.BytesIO(r.content)).convert("RGB").resize((512, 512), Image.LANCZOS)
        im.save(f"{out}/img_{i:04d}.png"); n += 1
    except Exception as e:
        print(i, e)
print("saved", n)
