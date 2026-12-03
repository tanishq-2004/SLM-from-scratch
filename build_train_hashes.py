"""Create SHA-256 hashes for the exact training story subset used by configs/small.yaml."""
from __future__ import annotations
import hashlib
import os
from src.data import load_tinystories_texts

def main():
    texts=load_tinystories_texts("train",200000,seed=42)
    path=os.path.join("data","train_story_hashes.txt")
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,"w",encoding="utf-8") as f:
        for text in texts:
            f.write(hashlib.sha256(text.encode("utf-8")).hexdigest()+"\n")
    print("wrote {} training-story hashes to {}".format(len(texts),path))

if __name__=="__main__": main()
