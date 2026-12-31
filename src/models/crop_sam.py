def predict(model,image,box,image_id,padding=0.25,multi=False):
    """Object-centric SAM inference with exact mask restoration."""
    return model.crop_predict(image,box,image_id,padding,multi)
