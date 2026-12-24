"""물고기 CNN 페이지에 들어갈 모델을 학습하고 결과를 index.html 안에 넣습니다.

실행:  python train_models.py             (전부 학습해 index.html에 저장, 1분 안팎)
       python train_models.py --seeds 8   (시작값을 바꿔 반복한 결과만 출력, 저장하지 않음)

사진은 labs/day04/fish_photos.csv에서 읽기만 합니다. 모델 구조와 사진 분할은 4일차 실습과 같습니다.
물고기 경계를 따는 작은 신경망은 여기서 학습하지 않고 페이지를 열 때마다 브라우저에서 학습합니다.
바꿔 볼 조건: EPOCHS, LR, COLOR(색 흔들기 세기), SEED
"""
import argparse, base64, csv, hashlib, io, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn

EPOCHS, LR, COLOR, SEED = 20, .03, .5, 100
HERE = Path(__file__).parent
CSV = HERE.parents[1] / "labs/day04/fish_photos.csv"
LABELS = ["Mola", "Pabda"]
ACTS = {"none": nn.Identity, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh,
        "relu": nn.ReLU, "leaky": nn.LeakyReLU, "gelu": nn.GELU}


def read_csv():
    with CSV.open(encoding="ascii") as f:
        return {r["id"]: base64.b64decode(r["jpeg"]) for r in csv.DictReader(f)}


def split(raw):
    """4일차 실습의 준비 3과 같은 방법으로 학습 240장, 검증 61장을 나눕니다."""
    unique = {}
    for key in sorted(raw):
        unique.setdefault(hashlib.sha256(raw[key]).hexdigest(), key)
    rng = np.random.default_rng(24)
    train, valid = [], []
    for label, count, shown, example in zip(
            LABELS, [143, 97],
            ["Mola/IMG20240821131212.jpg", "Pabda/1724590722036.jpg"],
            ["Mola/IMG20240821131230.jpg", "Pabda/1724590722071.jpg"]):
        keys = sorted(k for k in unique.values() if k.startswith(label + "/") and k not in (shown, example))
        rng.shuffle(keys)
        train += [example] + keys[:count - 1]
        valid += [shown] + keys[count - 1:]
    rng.shuffle(train)
    return train, valid


def batch(raw, ids):
    arr = np.stack([np.asarray(Image.open(io.BytesIO(raw[k])).convert("RGB").resize((48, 64))) for k in ids])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255, torch.tensor([LABELS.index(k.split("/")[0]) for k in ids])


def standard(x):
    """사진마다 채널 평균을 0, 표준편차를 1로 맞춰 배경색 단서를 줄입니다."""
    return (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True)


def network(act):
    A = ACTS[act]
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), A(), nn.MaxPool2d(2),
                         nn.Conv2d(8, 16, 3, padding=1), A(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(16 * 16 * 12, 2))


def train(act, seed, x, y):
    torch.manual_seed(seed)                     # 여섯 모델이 같은 가중치에서 출발
    model, g = network(act), torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for s in range(0, len(x), 24):
            b = x[s:s + 24]
            for axis in (3, 2):                 # 좌우, 상하 뒤집기
                b = torch.where(torch.rand(len(b), 1, 1, 1, generator=g) < .5, b.flip(axis), b)
            b = b + COLOR * torch.randn(len(b), 3, 1, 1, generator=g)
            opt.zero_grad()
            nn.functional.cross_entropy(model(b), y[s:s + 24]).backward()
            opt.step()
    return model.eval()


def fit(act):
    """다른 함수와 동시에 돌릴 수 있게 한 함수의 학습을 따로 떼어 둡니다."""
    torch.set_num_threads(2)
    raw = read_csv()
    x, y = batch(raw, split(raw)[0])
    return [p.detach().numpy() for p in train(act, SEED, standard(x), y).parameters()]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--acts", nargs="*", default=list(ACTS))
    ap.add_argument("--dump", help="대조용 PyTorch 계산값을 저장할 파일")
    a = ap.parse_args()
    torch.set_num_threads(2)
    raw = read_csv()
    tr, va = split(raw)
    (tx, ty), (vx, vy) = batch(raw, tr), batch(raw, va)
    tx, sx = standard(tx), standard(vx)
    right = lambda m: int((m(sx).argmax(1) == vy).sum())
    if a.seeds:
        for n in a.acts:
            print(f"{n:8s}", sorted(right(train(n, 100 + s, tx, ty)) for s in range(a.seeds)), "/ 61", flush=True)
        return

    with ProcessPoolExecutor(3) as pool:        # 세 함수씩 동시에 학습
        done = dict(zip(ACTS, pool.map(fit, ACTS)))
    models, swap = {}, {}                       # swap: ReLU 모델의 가중치에 함수만 바꿔 끼운 모델
    for box, source in ((models, lambda n: n), (swap, lambda n: "relu")):
        for n in ACTS:
            box[n] = network(n).requires_grad_(False)
            for p, v in zip(box[n].parameters(), done[source(n)]):
                p.copy_(torch.from_numpy(v))
    pred = torch.stack([models[n](sx).argmax(1) for n in ACTS])
    acc = {"own": {n: right(m) for n, m in models.items()}, "swap": {n: right(m) for n, m in swap.items()}}
    print("검증 61장 중 정답", json.dumps(acc))

    # 페이지에 넣을 검증 사진 16장: 실습의 A와 D, 여섯 모델 중 틀린 모델이 많은 순서, 어종마다 8장
    wrong = (pred != vy).sum(0)
    pick = []
    for k in (0, 1):
        idx = [i for i in range(61) if vy[i] == k]
        rest = sorted(idx[1:], key=lambda i: (-int(wrong[i]), i))
        half = rest[:4] + rest[4:][::max(1, len(rest[4:]) // 3)][:3]
        pick += [idx[0]] + half
    flat = lambda m: base64.b64encode(np.concatenate([p.numpy().ravel() for p in m.parameters()]).astype("<f4").tobytes()).decode()
    data = {"acc": acc, "weights": {n: flat(m) for n, m in models.items()},
            "photos": [{"id": va[i], "y": int(vy[i]), "jpg": base64.b64encode(raw[va[i]]).decode()} for i in pick]}
    page = HERE / "index.html"
    if page.exists():
        text = page.read_text(encoding="utf-8")
        text, n = re.subn(r'(<script id="data" type="application/json">).*?(</script>)',
                          lambda m: m[1] + json.dumps(data, separators=(",", ":")) + m[2], text, flags=re.S)
        assert n == 1, "index.html에서 데이터 자리를 찾지 못했습니다."
        page.write_text(text, encoding="utf-8", newline="\n")
        print("index.html에 저장", len(text) // 1024, "KB")
    if a.dump:
        out = {"valid_ids": va, "pred": pred.tolist()}
        for mode, ms in (("own", models), ("swap", swap)):
            for n, m in ms.items():
                rows = []
                for i in pick:
                    h, stat = sx[i:i + 1], []
                    for layer in m:
                        h = layer(h)
                        stat.append([h.min().item(), h.max().item(), h.sum().item(), h.pow(2).sum().sqrt().item()])
                    rows.append({"stat": stat, "score": h[0].tolist()})
                out[mode + "/" + n] = rows
        Path(a.dump).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
