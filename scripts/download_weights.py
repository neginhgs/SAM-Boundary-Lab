from src.config import ROOT
from scripts.download_dataset import download

if __name__ == "__main__":
    path=ROOT/"weights/sam_vit_b_01ec64.pth"
    download("https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",path)
    print("Checkpoint:",path)
