"""Stage `masks` (environment: sam3): hand and object masks of every frame with SAM 3.

The target hand and the manipulated object are given by the manual point prompts of
main/prompts.yaml on one frame; the SAM 3 tracker then follows both through the video. The prompt
frame can be anywhere in the video, so the masks are propagated forward and backward in time.
A target can also have negative points ("not this"): a point on the forearm keeps the hand mask
from covering the whole arm.

This is the point-prompted video task of the SAM 3 repository
(examples/sam3_for_sam2_video_task_example.ipynb): the tracker of the SAM 3 video model with the
`facebook/sam3` checkpoint. The SAM 3.1 multiplex predictor is not used: it keeps point-prompted
objects only on frames that a text-prompted pass has processed before, so a point-only run returns
empty masks everywhere except on the prompt frame.

Output: hand (F,H,W) bool, object (F,H,W) bool. A frame in which a target is not found (for example
fully occluded) keeps an empty mask.

Run by main/run.py as:  <sam3 python> main/stages/masks.py --videos easy_01 ... --prompts '{...}'
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from main.cache import Cache, video_shape  # noqa: E402

HAND_ID, OBJECT_ID = 1, 2      # object ids given to SAM 3 for the two targets
DEFAULTS = {}


def to_relative(points, width, height):
    """Pixel coordinates [[x, y], ...] -> coordinates relative to the image size, as SAM 3 expects."""
    return [[x / width, y / height] for x, y in points]


def points_and_labels(positive, negative):
    """Positive and negative clicks as one point list with SAM labels (1 = target, 0 = not the target)."""
    return list(positive) + list(negative), [1] * len(positive) + [0] * len(negative)


def collect_masks(outputs_per_frame, num_frames, height, width):
    """Tracker outputs {frame: {"out_obj_ids", "out_binary_masks"}} -> hand and object mask stacks."""
    hand = np.zeros((num_frames, height, width), dtype=bool)
    obj = np.zeros((num_frames, height, width), dtype=bool)
    for t, out in outputs_per_frame.items():
        ids = np.asarray(out["out_obj_ids"]).tolist()
        masks = np.asarray(out["out_binary_masks"]).astype(bool)
        for obj_id, target in ((HAND_ID, hand), (OBJECT_ID, obj)):
            if obj_id in ids:
                mask = masks[ids.index(obj_id)]
                if mask.shape != (height, width):
                    raise ValueError(f"frame {t}: mask shape {mask.shape}, expected {(height, width)}")
                target[t] = mask
    return hand, obj


def build_predictor():
    """Tracker of the SAM 3 video model (checkpoint `facebook/sam3` from the Hugging Face cache)."""
    import torch
    from sam3.model_builder import build_sam3_video_model

    # same global settings as the SAM 3 example notebook
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_sam3_video_model()
    predictor = model.tracker
    predictor.backbone = model.detector.backbone
    return predictor


def run_video(predictor, video_id, data_dir, cache_dir, prompt):
    import torch

    F, H, W = video_shape(data_dir, video_id)
    frames_dir = os.path.join(data_dir, video_id, "frames")
    outputs = {}
    with torch.inference_mode():
        state = predictor.init_state(video_path=frames_dir)
        for obj_id, target in ((HAND_ID, "hand"), (OBJECT_ID, "object")):
            points, labels = points_and_labels(prompt[f"{target}_points"], prompt.get(f"{target}_negative_points", []))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=prompt["frame"], obj_id=obj_id,
                points=torch.tensor(to_relative(points, W, H), dtype=torch.float32),
                labels=torch.tensor(labels, dtype=torch.int32),
            )
        for reverse in (False, True):                                          # forward, then backward in time
            for frame_idx, obj_ids, _, video_res_masks, _ in predictor.propagate_in_video(
                    state, start_frame_idx=prompt["frame"], max_frame_num_to_track=F, reverse=reverse,
                    tqdm_disable=True, propagate_preflight=True):
                masks = (video_res_masks > 0.0).cpu().numpy().reshape(len(obj_ids), H, W)
                outputs[int(frame_idx)] = {"out_obj_ids": np.asarray(list(obj_ids)), "out_binary_masks": masks}

    hand, obj = collect_masks(outputs, F, H, W)
    Cache(cache_dir, video_id, (F, H, W)).save("masks", hand=hand, object=obj)
    print(f"[{video_id}] masks: {len(outputs)}/{F} frames returned, "
          f"hand empty in {int((~hand.any(axis=(1, 2))).sum())} frames, "
          f"object empty in {int((~obj.any(axis=(1, 2))).sum())} frames, "
          f"median area hand {int(np.median(hand.sum(axis=(1, 2))))} px, "
          f"object {int(np.median(obj.sum(axis=(1, 2))))} px", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--prompts", required=True,
                    help='JSON {video_id: {"frame": t, "hand_points": [[x, y]], "object_points": [[x, y]], '
                         '"hand_negative_points": [...], "object_negative_points": [...]}}')
    ap.add_argument("--options", default="{}", help="JSON: the `masks` section of main/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    prompts = json.loads(a.prompts)

    import torch

    predictor = build_predictor()
    for video_id in a.videos:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        run_video(predictor, video_id, a.data_dir, a.cache_dir, prompts[video_id])


if __name__ == "__main__":
    main()
