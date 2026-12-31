import numpy as np

def predict(image, box, iterations=5, seed=42):
    import cv2
    # Border guarantees a known background even if the prompt spans the image.
    img=cv2.copyMakeBorder(image,1,1,1,1,cv2.BORDER_REPLICATE)
    x0,y0,x1,y1=box
    mask=np.zeros(img.shape[:2],dtype=np.uint8)
    bg=np.zeros((1,65),dtype=np.float64)
    fg=np.zeros_like(bg)
    cv2.setRNGSeed(int(seed))
    cv2.grabCut(img,mask,(x0+1,y0+1,x1-x0,y1-y0),bg,fg,iterations,cv2.GC_INIT_WITH_RECT)
    return np.isin(mask[1:-1,1:-1],[cv2.GC_FGD,cv2.GC_PR_FGD])
