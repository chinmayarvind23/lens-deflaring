import argparse, base64, io, json, os, time
from pathlib import Path
from PIL import Image, ImageOps, ImageChops
from openai import OpenAI

PROMPT = '''Edit this full nighttime photograph, which is already deflared. Correct only corrupted road sign faces, including smaller secondary signs. Follow the supplied notes exactly. Preserve correct existing text and symbols; do not invent illegible content. Preserve sign positions, sizes, perspective, borders, lighting, color, reflectivity and apparent sharpness. Leave all other scene elements unchanged, including poles, road, sky, buildings, vegetation, lights and exposure. Do not perform extra deflaring or beautification. Return the same full framing and aspect ratio. Prioritize faithful restoration over aesthetics.'''

def main():
    p = argparse.ArgumentParser()
    p.add_argument('input_dir', type=Path)
    p.add_argument('output_dir', type=Path)
    p.add_argument('--model', default='gpt-image-2.5-sunburst')
    p.add_argument('--quality', default='medium', choices=['low','medium','high'])
    a = p.parse_args()
    if not a.input_dir.is_dir(): p.error('Input directory does not exist')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    cache = a.output_dir / '_attempts'; cache.mkdir(exist_ok=True)
    client = OpenAI(max_retries=0)
    paths = sorted(x for x in a.input_dir.iterdir() if x.suffix.lower() in {'.png','.jpg','.jpeg','.webp'})
    for i, src in enumerate(paths,1):
        dest = a.output_dir / (src.name + '_restored.png')
        if dest.exists(): continue
        original = Image.open(src).convert('RGB')
        print(f'\n[{i}/{len(paths)}] {src.name} — {original.size}')
        original.show(title=src.name)
        folder = cache / src.name; folder.mkdir(exist_ok=True)
        previous = sorted(folder.glob('*_preview.png'))
        notes = ''
        generated = None; record = None
        if previous:
            print('Cached attempt available.')
            if input('Review latest cached attempt? [Y/n] ').strip().lower() != 'n':
                preview = previous[-1]; record = json.loads(preview.with_name(preview.name.replace('_preview.png','.json')).read_text())
                generated = Image.open(preview).convert('RGB'); notes = record['notes']
        while True:
            if generated is None:
                new = input(f'Notes (Enter keeps {notes!r}; /skip or /quit): ').strip()
                if new == '/quit': return
                if new == '/skip': break
                if new: notes = new
                prompt = PROMPT + '\nImage-specific instructions: ' + (notes or 'None. Restore only clearly inferable content.')
                if input('Send one paid image edit? [y/N] ').strip().lower() != 'y': break
                try:
                    with src.open('rb') as f:
                        result = client.images.edit(model=a.model,image=f,prompt=prompt,size='auto',quality=a.quality,output_format='png',n=1)
                    raw = base64.b64decode(result.data[0].b64_json)
                    stamp = str(time.time_ns()); (folder / (stamp+'_raw.png')).write_bytes(raw)
                    full = Image.open(io.BytesIO(raw)).convert('RGB')
                    if abs(full.width/full.height-original.width/original.height)>0.02:
                        print('WARNING: generated aspect ratio differs; resizing may distort geometry.')
                    generated = full.resize(original.size,Image.Resampling.LANCZOS)
                    generated.save(folder / (stamp+'_preview.png'))
                    usage = getattr(result,'usage',None)
                    record = {'source':str(src),'notes':notes,'prompt':prompt,'model':a.model,'quality':a.quality,'raw_size':full.size,'output_size':original.size,'usage':usage.model_dump() if hasattr(usage,'model_dump') else None,'attempt':stamp}
                    (folder / (stamp+'.json')).write_text(json.dumps(record,indent=2))
                    print('API usage:',record['usage'])
                except Exception as e:
                    print('Request or processing failed:',e); print('No automatic retry. Check API usage before retrying.'); break
            panel = Image.new('RGB',(original.width*2,original.height)); panel.paste(original,(0,0)); panel.paste(generated,(original.width,0)); panel.show(title='Original | Generated')
            while True:
                choice = input('[a] accept, [r] regenerate, [d] difference, [s] skip, [q] quit: ').strip().lower()
                if choice=='d': ImageChops.difference(original,generated).point(lambda x:min(255,x*4)).show(title='Amplified RGB difference'); continue
                if choice in {'a','r','s','q'}: break
            if choice=='q': return
            if choice=='s': break
            if choice=='a':
                dest.with_suffix('.json').write_text(json.dumps(record,indent=2)); generated.save(dest); print('Saved',dest); break
            generated=None

if __name__=='__main__': main()
