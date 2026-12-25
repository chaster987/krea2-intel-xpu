"""Resident local Krea 2 session. Plain prompt or a JSON request per line."""
import time
START = time.perf_counter()
import argparse
import os
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
import torch
from PIL import Image
from krea2_intel_xpu import Krea2SingleStreamDiT, QwenImageVAEDecoder2D, query_host_memory
from krea2_intel_xpu.text_encoder import encode_krea2_prompt

ROOT = Path(os.environ.get("KREA2_CACHE_DIR", r"D:\krea2-xpu-cache" if os.path.isdir(r"D:\krea2-xpu-cache") else ".cache"))
MODELS = ROOT / 'models'
DEV = torch.device('xpu')

def budget(width, height):
    ratio = width * height / (1536 * 1024)
    return 2.5 + 2 * ratio, 1.25 + 1.75 * ratio

class Session:
    def __init__(self):
        self.cache = OrderedDict()
        self.dit = self.vae = None

    def close(self):
        if self.dit is not None:
            self.dit.close()
        self.dit = self.vae = None
        self.cache.clear()
        torch.xpu.empty_cache()

    @torch.no_grad()
    def render(self, prompt, seed, width, height, steps=4):
        if type(steps) is not int or steps < 1:
            raise ValueError('steps must be a positive integer')
        start = time.perf_counter()
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt)>1024:
            raise ValueError("Use a nonempty prompt of up to 1024 characters")
        if any(type(n) is not int or not 256 <= n <= 2048 or n%16 for n in (width,height)) or width*height>2048*1536:
            raise ValueError("Use multiples of 16, 256..2048, up to 3 MP")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Invalid seed")
        floors = budget(width,height)
        if self.dit is not None:
            # Warm allocator already owns decoder workspaces. Use hysteresis to
            # avoid throwing away blocks on every transient pressure spike.
            floors = (floors[0]-1.25, floors[1]-0.25)
            self.dit.uma_engine.rebalance(*floors,grow=False)
        lookup = time.perf_counter()
        hit = prompt in self.cache
        if not hit:
            ctx, _ = encode_krea2_prompt(prompt, str(MODELS/'qwen3vl_4b_int8_convrot.safetensors'),
                str(MODELS/'qwen3vl_tokenizer/tokenizer.json'),DEV)
            self.cache[prompt] = ctx.cpu()
            while len(self.cache)>8 or sum(t.nbytes for t in self.cache.values())>64<<20:
                self.cache.popitem(last=False)
        else:
            ctx = self.cache[prompt]
            self.cache.move_to_end(prompt)
        encoded = time.perf_counter()
        print(f"seed={seed} cache={hit} encode={encoded-lookup:.4f}s")
        cold = self.dit is None
        if cold:
            mem = query_host_memory()
            room = min(mem.avail_phys_gb-floors[0],mem.commit_avail_gb-floors[1])
            if room < 3.7:
                raise MemoryError(mem.summary())
            count = max(1,min(27,int((room-3.0)/0.46)))
            if os.environ.get("KREA_FULL", "auto") != "0" and room >= 14.85:
                count = 28
            self.dit = Krea2SingleStreamDiT(str(MODELS/'krea2_turbo_int8_convrot.safetensors'),DEV,
                max_resident_blocks=count, lazy=True)
        n = self.dit.uma_engine.rebalance(*floors, grow=not cold)
        mem = query_host_memory()
        if min(mem.avail_phys_gb-floors[0],mem.commit_avail_gb-floors[1]) < -0.2:
            raise MemoryError(mem.summary())
        ready = time.perf_counter()
        print(f"cold={cold} load+budget={ready-encoded:.3f}s resident={n}/28 {mem.summary()}")
        # Decode weights can be assembled on CPU during the first GPU pass.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = None
            if self.vae is None:
                future = pool.submit(QwenImageVAEDecoder2D.from_safetensors,
                    str(MODELS/'qwen_image_vae.safetensors'), 'cpu', torch.bfloat16)
            z, logs = self.dit.sample_turbo_4step(height,width,ctx,steps=steps,seed=seed)
            torch.xpu.synchronize()
        print("block passes ms", [row["total_ms"] for row in logs])
        print("reads / exposed IO ms / transfer+pack ms", [(r["reads"], r["io_wait_ms"],r["dma_pack_ms"]) for r in logs])
        sampled = time.perf_counter()
        print(f"sample={sampled-ready:.3f}s {query_host_memory().summary()}")
        torch.xpu.empty_cache()
        if self.vae is None:
            self.vae = future.result().to(DEV)
        img = self.vae(z.contiguous(memory_format=torch.channels_last))
        if not torch.isfinite(img).all():
            raise RuntimeError("Nonfinite image")
        arr = ((img[0].float().clamp(-1,1)+1)*127.5).permute(1,2,0).cpu().numpy().astype('uint8')
        path = ROOT/'session'/f'{time.time_ns()}_{seed}.png'
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(arr).save(path, compress_level=1)
        end = time.perf_counter()
        print(f"decode+save={end-sampled:.3f}s request={end-start:.3f}s elapsed={end-START:.3f}s {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--width',type=int,default=1536)
    parser.add_argument('--height',type=int,default=1024)
    args=parser.parse_args()
    if not torch.xpu.is_available() or torch.xpu.mem_get_info()[0]<20*1024**3:
        raise SystemExit("Need at least 20 GiB free XPU space on startup")
    session = Session()
    last = ''
    print("Enter prompt, blank to repeat, /clear to unload, /quit to exit")
    try:
        for line in sys.stdin:
            line=line.strip()
            if line=='/quit':
                break
            if line=='/clear':
                session.close()
                last=''
                print("Unloaded")
                continue
            try:
                req=json.loads(line) if line.startswith('{') else {'prompt':line or last}
                if not isinstance(req,dict):
                    raise ValueError("Expected JSON object")
                seed=req.get('seed',args.seed)
                prompt=req.get('prompt',last)
                session.render(prompt,seed,req.get('width',args.width),req.get('height',args.height),req.get('steps',4))
                last=prompt
                args.seed=seed+1
                torch.xpu.empty_cache()
            except (ValueError,MemoryError,RuntimeError,OSError) as exc:
                print(f'Error: {exc}',file=sys.stderr)
                if not isinstance(exc,ValueError):
                    session.close()
                if not sys.stdin.isatty():
                    raise
    finally:
        session.close()

if __name__=='__main__':
    main()

