"""Download official COCO annotations and only the reproducibly selected images."""
import argparse
import concurrent.futures
import shutil
import urllib.request
import zipfile
from pathlib import Path
from src.config import ROOT,load_config
from src.dataset import ANNOTATIONS,IMAGES,MANIFEST,write_manifest,load_manifest

def download(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+".part")
    if path.exists() and path.stat().st_size:
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as r, temp.open("wb") as w:
                shutil.copyfileobj(r,w)
            temp.replace(path)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt==2:
                raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/default.yaml")
    p.add_argument("--demo",action="store_true")
    p.add_argument("--regenerate",action="store_true")
    args=p.parse_args()
    cfg=load_config(args.config)
    if not ANNOTATIONS.exists():
        archive=ROOT/"data/annotations_trainval2017.zip"
        download("https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",archive)
        ANNOTATIONS.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as z, z.open("annotations/instances_val2017.json") as r, ANNOTATIONS.open("wb") as w:
            shutil.copyfileobj(r,w)
    manifest=write_manifest(cfg) if args.regenerate or not MANIFEST.exists() else load_manifest(cfg)
    rows=[row for split in manifest["splits"].values() for row in (split[:10] if args.demo else split)]
    def fetch(row):
        name=row["file_name"]
        download("https://s3.amazonaws.com/images.cocodataset.org/val2017/"+name,IMAGES/name)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i,_ in enumerate(pool.map(fetch,rows),1):
            if i%20==0 or i==len(rows): print(f"Images ready: {i}/{len(rows)}")
    print("Fixed splits:",MANIFEST)
if __name__=="__main__": main()
