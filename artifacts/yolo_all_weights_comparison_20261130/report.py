import csv
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ["MPLCONFIGDIR"] = "/tmp/avsim-balanced-detection-test-mpl"

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[1]
DATA = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15")
NAMES = ("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")
SAMPLES = (
    "images/test/avlight_691503446_000338_0237.75m.png",
    "images/test/avlight_691503446_000435_0298.25m.png",
    "images/test/avlight_691503446_000119_0064.75m.png",
    "images/test/avlight_691503446_000456_0310.50m.png",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_for(model):
    paths = model["aliases"].split(" | ")
    path = Path(next((value for value in paths if "/weights/" in value), paths[0]))
    if path.suffix == ".torchscript":
        return "public-signal"
    if path.parent.name == "models":
        return path.stem
    run = path.parent.parent
    family = run.name
    if "bbox-balanced-622-2026" in family:
        family = "balanced-repeat"
    elif family == "yolo26s-FT-v1-bbox-balanced-622":
        family = "balanced-622"
    elif family == "yolo26s-FT-v1-history":
        family = "5class-full-SSD"
    elif "yolo26s-FT-v1-history" in path.parts:
        position = path.parts.index("yolo26s-FT-v1-history")
        family = "hist-" + path.parts[position + 1][:15]
    else:
        family = family.replace("yolo26s-", "")
    return f"{family}/{path.stem}"


def percent(value):
    return f"{100 * float(value):.2f}%"


def main():
    models = {row["model_id"]: row for row in read_csv(OUTPUT / "models.csv")}
    inventory = read_csv(OUTPUT / "inventory.csv")
    raw = read_csv(OUTPUT / "metrics.csv")
    failures = [row for row in models.values() if row["status"] == "failed"]
    if len(models) != 43 or failures:
        raise ValueError(f"평가가 끝나지 않았습니다: {len(models)} models; failed={failures}")
    metrics = {(row["model_id"], row["scope"], row["class"]): row for row in raw}
    labels = {key: label_for(model) for key, model in models.items()}
    ranks = {}
    for scope in ("all", "avsim", "public"):
        for mode, category in ((4, "common4"), (5, "all")):
            order = sorted(models, key=lambda key: float(metrics[key, scope, category]["AP50_95"]), reverse=True)
            ranks[scope, mode] = {key: index for index, key in enumerate(order, 1)}
    comparison = []
    for model_id in models:
        for scope in ("all", "avsim", "public"):
            a, b = metrics[model_id, scope, "common4"], metrics[model_id, scope, "all"]
            row = {"model_id": model_id, "model": labels[model_id], "scope": scope, "rank_4class": ranks[scope, 4][model_id], "rank_5class": ranks[scope, 5][model_id], "supports_4class": a["eligible"], "supports_5class": b["eligible"], "images": a["images"]}
            for key in ("AP50", "AP50_95", "precision_conf025", "recall_conf025", "f1_conf025"):
                row[f"{key}_4class"] = float(a[key])
                row[f"{key}_5class"] = float(b[key])
                row[f"{key}_5_minus_4_pp"] = 100 * (float(b[key]) - float(a[key]))
            row["school_zone_AP50"] = metrics[model_id, scope, "school_zone_sign"]["AP50"]
            row["school_zone_AP50_95"] = metrics[model_id, scope, "school_zone_sign"]["AP50_95"]
            comparison.append(row)
    write_csv(OUTPUT / "mode_comparison.csv", comparison)
    for scope in ("all", "avsim", "public"):
        rows = [row for row in comparison if row["scope"] == scope]
        write_csv(OUTPUT / f"leaderboard_{scope}_4class.csv", sorted(rows, key=lambda row: row["rank_4class"]))
        write_csv(OUTPUT / f"leaderboard_{scope}_5class.csv", sorted(rows, key=lambda row: row["rank_5class"]))
    aliases = []
    for row in inventory:
        model_id = row["model_id"]
        aliases.append({**row, "model_label": labels[model_id], "evaluation_status": models[model_id]["status"], "evidence": models[model_id]["evidence"], "all_4class_AP50_95": metrics[model_id, "all", "common4"]["AP50_95"], "all_5class_AP50_95": metrics[model_id, "all", "all"]["AP50_95"]})
    write_csv(OUTPUT / "all_pt_files.csv", aliases)
    winners = {"all_4class": min(models, key=lambda key: ranks["all", 4][key]), "all_5class": min(models, key=lambda key: ranks["all", 5][key]), "avsim_4class": min(models, key=lambda key: ranks["avsim", 4][key]), "avsim_5class": min(models, key=lambda key: ranks["avsim", 5][key])}
    write_csv(OUTPUT / "selected_models.csv", [{"criterion": criterion, "model_id": key, "model": labels[key], "path": models[key]["path"], "aliases": models[key]["aliases"]} for criterion, key in winners.items()])
    script = {key: "" for key in aliases[0]}
    script.update(path=models["m043"]["path"], model_id="m043", status="ready", task="detect", names=models["m043"]["names"], model_label=labels["m043"], evaluation_status=models["m043"]["status"], evidence=models["m043"]["evidence"], all_4class_AP50_95=metrics["m043", "all", "common4"]["AP50_95"], all_5class_AP50_95=metrics["m043", "all", "all"]["AP50_95"])
    script["bytes"] = Path(script["path"]).stat().st_size
    write_csv(OUTPUT / "all_weight_files.csv", [*aliases, script])
    class_winners = []
    for scope in ("all", "avsim"):
        for name in NAMES:
            candidates = [metrics[key, scope, name] for key in models if metrics[key, scope, name]["eligible"] == "1" and int(metrics[key, scope, name]["ground_truth"]) > 0]
            if not candidates:
                continue
            row = max(candidates, key=lambda item: float(item["AP50_95"]))
            class_winners.append({"scope": scope, "class": name, "model_id": row["model_id"], "model": labels[row["model_id"]], **{key: row[key] for key in ("AP50", "AP50_95", "precision_conf025", "recall_conf025", "f1_conf025", "ground_truth", "tp", "fp", "fn")}})
    write_csv(OUTPUT / "class_winners.csv", class_winners)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), layout="constrained")
    for ax, mode in zip(axes, (4, 5)):
        selected = sorted((row for row in comparison if row["scope"] == "all"), key=lambda row: row[f"rank_{mode}class"])[:12]
        values = [100 * row[f"AP50_95_{mode}class"] for row in selected]
        positions = np.arange(len(selected))
        ax.barh(positions, values, color=["#177c75"] + ["#809eb9"] * (len(selected) - 1))
        ax.set_yticks(positions, [f"{row['model_id']} {row['model']}" for row in selected], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.15)
        ax.set_xlabel("mAP50-95 (%)")
        ax.set_title(f"Same 3,150 test images: {mode}-class evaluation")
        ax.spines[["top", "right"]].set_visible(False)
        for y, value in zip(positions, values):
            ax.text(value + 0.3, y, f"{value:.2f}", va="center", fontsize=9)
    fig.savefig(OUTPUT / "rankings.png", dpi=150)
    plt.close(fig)
    selected = list(dict.fromkeys([winners["all_4class"], winners["all_5class"], winners["avsim_5class"], "m035"]))
    sample_predictions = {}
    for model_id in selected:
        source = Path(models[model_id]["evidence"]) / "predictions_conf025.csv"
        sample_predictions[model_id] = [row for row in read_csv(source) if row["image"] in SAMPLES]
    sample_dir = OUTPUT / "examples"
    sample_dir.mkdir(exist_ok=True)
    for number, filename in enumerate(SAMPLES, 1):
        frame = cv2.imread(str(DATA / filename))
        labels_path = DATA / "labels/test" / f"{Path(filename).stem}.txt"
        truth = [list(map(float, line.split())) for line in labels_path.read_text().splitlines() if line.strip()]
        panels = []
        for model_id in ("GT", *selected):
            panel = np.full((680, 640, 3), 245, dtype=np.uint8)
            panel[40:] = frame
            title = "Ground truth" if model_id == "GT" else f"{model_id} {labels[model_id]}"
            cv2.putText(panel, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(panel, Path(filename).stem, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (20, 20, 20), 1, cv2.LINE_AA)
            boxes = []
            if model_id == "GT":
                for index, cx, cy, w, h in truth:
                    boxes.append((NAMES[int(index)], (cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640))
            else:
                for row in sample_predictions[model_id]:
                    if row["image"] == filename:
                        boxes.append((row["class"] + f" {float(row['confidence']):.2f}", *[float(row[key]) for key in ("x1", "y1", "x2", "y2")]))
            for name, x1, y1, x2, y2 in boxes:
                color = (50, 215, 50) if model_id == "GT" else (0, 170, 255)
                cv2.rectangle(panel, (round(x1), round(y1) + 40), (round(x2), round(y2) + 40), color, 1)
                cv2.putText(panel, name, (round(x1), max(52, round(y1) + 36)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1, cv2.LINE_AA)
            panels.append(panel)
        cv2.imwrite(str(sample_dir / f"{number:02d}.jpg"), np.concatenate(panels, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 93])
    leader_rows = []
    for row in sorted((row for row in comparison if row["scope"] == "all"), key=lambda row: row["rank_4class"]):
        key = row["model_id"]
        a, b = metrics[key, "avsim", "common4"], metrics[key, "avsim", "all"]
        leader_rows.append(f"| {key} {row['model']} | {row['supports_4class']}/{row['supports_5class']} | {100*row['AP50_95_4class']:.2f}% | {100*row['AP50_95_5class']:.2f}% | {row['AP50_95_5_minus_4_pp']:+.2f}%p | {percent(a['AP50_95'])} | {percent(b['AP50_95'])} |")
    winner_rows = []
    for title, key, scope, category in (("전체 4클래스", winners['all_4class'], 'all', 'common4'), ("전체 5클래스", winners['all_5class'], 'all', 'all'), ("AVSim 4클래스", winners['avsim_4class'], 'avsim', 'common4'), ("AVSim 5클래스", winners['avsim_5class'], 'avsim', 'all')):
        row = metrics[key, scope, category]
        winner_rows.append(f"| {title} | {key} {labels[key]} | {percent(row['AP50'])} | {percent(row['AP50_95'])} | {percent(row['precision_conf025'])} | {percent(row['recall_conf025'])} |")
    text = f'''# 전체 보관 가중치의 4클래스·5클래스 비교

2026-11-30 · main/M3 신호기·보호구역 표지 및 sub 객체 위치 검출

## 비교 결과

모든 순위의 기본 기준은 mAP50–95다. AP50, 고정 신뢰도 정밀도·검출률·F1도 CSV에 함께 기록했다. 조건별 최고 모델은 아래와 같다.

| 평가 범위 | 최고 모델 | mAP50 | mAP50–95 | 정밀도 | 검출률 |
|---|---|---:|---:|---:|---:|
{chr(10).join(winner_rows)}

전체 5클래스를 한 모델로 다루는 비교 후보는 **m001, `20261129-044638-z752d3i2/weights/best.pt`**를 권한다. 전체 5클래스와 AVSim의 두 평가 경우에서 mAP50–95가 가장 높았다. 이 가중치는 팀 `models/event_signal_5class.pt`와 모든 추론 텐서가 동일하다. 현재 ROS용 ONNX의 원본인 SSD history best(m041)와는 다른 가중치이며 이번에는 내보내기·설치를 변경하지 않았다.

4클래스 mAP50–95 1위는 m028, `20261127-090330-54kr03rd/weights/last.pt`다. 보호구역 표지 AP50–95는 m028이 3.06%, m001이 16.39%여서 표지를 포함하면 순위가 바뀐다. 전체 5클래스 mAP는 `(4클래스 mAP × 4 + 표지 AP) / 5`다. 따라서 m028은 `(38.98 × 4 + 3.06) / 5 ≈ 31.80%`, m001은 `(38.28 × 4 + 16.39) / 5 ≈ 33.90%`가 된다. 4클래스 AP50만 비교하면 m001이 60.29%로 m028의 59.67%보다 높으므로 어떤 지표를 기준으로 골랐는지 함께 확인한다.

표지만 따로 보면 균형 학습의 `last.pt`(m037)가 AP50–95 24.67%로 가장 높다. AVSim 표지 검출률은 m037 32.02%, m001 19.77%다. 전체 평균의 우위가 모든 개별 클래스의 우위를 뜻하지 않는다. [클래스별 최고 모델](class_winners.csv)

각 모델 ID의 실제 경로와 best/last·복사본 관계는 [전체 파일별 결과](all_weight_files.csv), [모델 목록](models.csv), [조건별 선택 가중치](selected_models.csv)에서 확인한다. 모델마다 동일한 시험 사진·정답을 사용했다. 이미지 검출 평가이며 신호색·제동·완주 성능의 순위로 해석하지 않는다.

## 요청한 두 평가 경우

가중치와 예측 결과를 고정하고, 4클래스는 person·car·traffic_cone·traffic_light만, 5클래스는 school_zone_sign까지 포함해 집계했다. 두 경우의 전체 대상 사진은 같은 3,150장이다. 4클래스 정답은 14,459개, 5클래스 정답은 14,990개다. 표지 예측과 정답은 4클래스 지표에서 함께 제외한다.

정밀도·검출률·F1은 해당 범위의 정답·예측·일치 상자 수를 합산한 값이다. 학습 로그의 클래스별 macro F1과 평균 방식 및 신뢰도 기준이 다르다. 두 평가 경우는 같은 모델 출력의 평가 범위를 바꾼 것으로, 검출 헤드를 다시 학습하거나 추론 속도가 달라지는 두 실행을 만든 결과가 아니다.

표지 클래스가 없는 모델도 5클래스 평가에 포함했다. 표지 AP와 검출률은 0이며 미지원 표기를 붙인다. 따라서 전체 시험에서 4클래스 전용 모델의 5클래스 mAP는 4클래스 mAP의 4/5가 된다. 이는 표지를 평가 대상에 추가한 영향이며 같은 물체의 검출이 갑자기 나빠진 결과가 아니다. 5클래스 모델에서도 차이는 클래스별 AP와 평균 대상의 변화다.

AVSim 촬영분에는 사람·신호기·표지 정답만 있다. AVSim 4클래스 mAP는 정답이 있는 사람·신호기 두 클래스의 평균, 5클래스 mAP는 표지를 더한 세 클래스의 평균이다. 차량·콘의 AVSim 검출률은 평가할 수 없다. 공개 자료에는 표지 정답이 없어 해당 범위의 4·5클래스 평균 대상은 같다.

[모든 모델의 두 경우 전체 지표와 변화량](mode_comparison.csv) · [4클래스 순위](leaderboard_all_4class.csv) · [5클래스 순위](leaderboard_all_5class.csv) · [AVSim 4클래스](leaderboard_avsim_4class.csv) · [AVSim 5클래스](leaderboard_avsim_5class.csv) · [각 경우 상위 12개 그림](rankings.png)

## 모든 모델의 점수

지원 4/5의 1은 해당 평가의 모든 클래스를 모델이 지원함을 뜻한다. 0인 모델도 누락 클래스의 AP를 0으로 포함해 표에 남겼다. 사전학습 COCO 모델은 사람·car·신호기, pose는 사람, 공개 신호등 모델은 신호기만 평가할 수 있다.

| 모델 | 지원 4/5 | 전체 4클래스 mAP50–95 | 전체 5클래스 mAP50–95 | 5−4 변화 | AVSim 4클래스 | AVSim 5클래스 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(leader_rows)}

## 범위와 동일 조건

- 프로젝트 training_results, 팀 models, Windows 학습 번들·SSD 결과와 알려진 SSD history에서 실제 .pt 파일 49개를 확인했다. 추론에 쓰는 EMA 또는 model의 모든 state_dict 텐서·클래스·task를 대조해 42개 고유 가중치로 묶었다. 같은 가중치의 복사본은 한 번 평가하고 모든 파일을 연결했다. 식별에는 BLAKE2b를 사용했다.
- 이전에 사용한 공개 신호등 TorchScript를 추가해 총 43개 고유 모델, 50개 실제 가중치 파일을 다뤘다. ONNX는 별도 학습 모델이 아닌 기존 배포 변환본이며 원본 .pt의 비교 결과와 구분한다.
- 동일한 `event_detection_5class_public_school_zone_80_5_15` test 3,150장·정답 14,990개다. AVSim은 516장·2,542개, 공개 자료는 2,634장·12,448개다. 원본 데이터·라벨은 수정하지 않았다.
- 전처리된 640×640 BGR uint8, 배치 4, 증강 없음, AP 수집 하한 0.001, 신뢰도 0.25, 같은 클래스 IoU 0.50 이상의 일대일 대응이다. NMS IoU는 0.7이다. AP50–95는 0.50~0.95의 평균이며 고정 신뢰도의 검출률과 다르다.
- 7클래스의 school_zone_start/end는 동일 school_zone_sign으로 합치고 IoU 0.7의 같은 클래스 NMS를 적용했다. crosswalk는 현재 두 평가의 대상에서 제외했다. COCO는 car만 car로 대응하며 bus·truck을 임의로 합치지 않았다. 공개 신호등의 red/yellow/green/off/wait_on은 몸체 위치 하나로 합쳤고 색 정확도는 평가하지 않았다.
- RTX 3060에서 모델을 순차 실행했다. .pt는 CUDA FP16이고 공개 TorchScript는 원본 내보내기 방식에 맞춰 CUDA FP32다. 모든 모델의 예측은 동일 입력 사진에서 얻었다. 파일 읽기는 메모리에 보관해 반복했다. 모델별 inference 시간·PyTorch 메모리는 [실행 목록](models.csv)에 있으며 Unity 동시 VRAM이나 ROS 지연과 다르다.
- 기존과 같은 조건으로 이미 완료한 3개 .pt의 전체·클래스별 지표와 예측은 기존 평가 근거를 재사용했다. 재사용 모델은 models.csv의 상태와 evidence에 표시했다. 새 모델과 재사용 모델의 순수 추론 조건은 같지만 전체 처리 시간은 입력 캐시 조건이 달라 직접 속도 순위를 내지 않는다.
- v8 등 설정 파일은 있지만 저장된 가중치가 없는 결과 폴더 5개는 실행할 모델이 없어 점수를 만들지 않았다. [가중치 없는 폴더](runs_without_weights.csv)

## 자료 분리와 결과의 의미

현재 보관된 각 학습 데이터의 train 목록과 이번 test의 파일명 중복은 0개였다. 매니페스트가 있는 5·7클래스 자료는 촬영 그룹 중복도 0개였다. 이전 4클래스 자료는 매니페스트가 없어 파일명 중복만 확인했으며, 당시 모든 데이터 버전의 불변 원본까지 복원한 검사는 아니다. 공개 사전학습 모델의 원래 학습 자료 중복은 확인하지 못했다. [확인 기록](training_overlap_audit.csv)

이번 test는 이전 모델 진단과 이번 선택에 반복 사용한 비교 자료다. 새 독립 최종 시험으로 부르지 않는다. 공개 자료의 부분 주석·자동 보완 라벨 때문에 미일치 예측이 모두 실제 오검출을 뜻하지 않는다. 상자 위치 인식·신호 대상 선택·색 판독·실제 제동은 서로 다른 확인 단계다.

과거 실행은 학습 데이터·초기 가중치·epoch 등이 서로 다르다. 서로 다른 모델의 순위 차이를 학습 클래스 수 하나의 효과로 설명하지 않는다. 같은 모델 안에서 4→5클래스로 평가 범위를 늘린 변화와 서로 다른 학습 실행의 차이를 구분한다.

정답·모델 비교 그림은 같은 네 장면을 모든 선택 모델에 적용했다. [원거리 신호](examples/01.jpg) · [가까운 신호](examples/02.jpg) · [보호구역 표지](examples/03.jpg) · [보행자 장면](examples/04.jpg). 이 그림은 전체 시험을 대체하지 않는다.

학습·가중치 수정·ONNX 내보내기·주행 모델 교체·새 Unity 주행은 실행하지 않았다.

## 원자료

[파일 인벤토리](inventory.csv) · [모델별 실행](models.csv) · [모든 클래스별 지표](metrics.csv) · [클래스별 최고 모델](class_winners.csv) · [평가 로그](evaluation.log) · [평가 코드](evaluate_all.py) · [인벤토리 코드](inventory.py) · [집계 코드](report.py)
'''
    (OUTPUT / "README.egm.md").write_text(text, encoding="utf-8")
    for name, key in winners.items():
        print(name, key, labels[key], models[key]["aliases"])
    print("report", OUTPUT / "README.egm.md")


if __name__ == "__main__":
    main()
