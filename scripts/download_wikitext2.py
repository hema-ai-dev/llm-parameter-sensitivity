#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from datasets import load_dataset

def main():
    # 你希望最终放到的目录
    save_dir = "data/wikitext2"

    os.makedirs(save_dir, exist_ok=True)

    print("Downloading WikiText-2 (raw)...")

    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        cache_dir=save_dir
    )

    # 显式保存为 arrow 文件，方便离线加载
    dataset.save_to_disk(save_dir)

    print(f"[OK] WikiText-2 saved to: {os.path.abspath(save_dir)}")

if __name__ == "__main__":
    main()
