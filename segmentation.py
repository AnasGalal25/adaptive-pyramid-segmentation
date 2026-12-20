import argparse
import time
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


MIN_CONTRAST = 15
MIN_REGION_SIZE = 20
ALPHA = 0.08
COLOR_GROUP_DIST = 20
MIN_GROUP_PX = 300
VAR_KSIZE = 3


def local_lab_variance(lab, ksize=VAR_KSIZE):
    k = (ksize, ksize)
    mean = cv2.boxFilter(lab, ddepth=-1, ksize=k)
    sq_mean = cv2.boxFilter(lab * lab, ddepth=-1, ksize=k)
    var = np.maximum(sq_mean - mean * mean, 0.0)
    return var.sum(axis=2)


def build_adjacency(label, H, W):
    p0 = np.concatenate([label[:, :-1].ravel(), label[:-1, :].ravel()])
    p1 = np.concatenate([label[:, 1:].ravel(), label[1:, :].ravel()])
    cross = p0 != p1
    p0, p1 = p0[cross], p1[cross]
    a = np.minimum(p0, p1)
    b = np.maximum(p0, p1)
    keys = a.astype(np.int64) * (H * W) + b.astype(np.int64)
    _, first = np.unique(keys, return_index=True)
    return a[first], b[first]


def pick_survivors(n_cells, adj_a, adj_b, variance):
    all_a = np.concatenate([adj_a, adj_b])
    all_b = np.concatenate([adj_b, adj_a])
    sort_idx = np.argsort(all_a, kind='stable')
    all_a = all_a[sort_idx]
    all_b = all_b[sort_idx]
    cell_start = np.searchsorted(all_a, np.arange(n_cells + 1))

    survivor = np.zeros(n_cells, dtype=bool)
    blocked = np.zeros(n_cells, dtype=bool)

    order = np.argsort(variance, kind='stable')
    for c in order:
        if blocked[c]:
            continue
        survivor[c] = True
        neighbours = all_b[cell_start[c]:cell_start[c + 1]]
        blocked[neighbours] = True

    return survivor


def link_to_survivors(n_cells, survivor, adj_a, adj_b, mu, size,
                      min_contrast, min_region_size, alpha):
    all_a = np.concatenate([adj_a, adj_b])
    all_b = np.concatenate([adj_b, adj_a])

    mask = (~survivor[all_a]) & survivor[all_b]
    ns = all_a[mask]
    sv = all_b[mask]

    parent = np.arange(n_cells, dtype=np.int32)
    noise = np.zeros(n_cells, dtype=bool)

    if ns.size == 0:
        return parent, noise

    diffs = mu[ns] - mu[sv]
    dists = np.sqrt((diffs ** 2).sum(axis=1))

    order = np.lexsort((dists, ns))
    ns_s, sv_s, d_s = ns[order], sv[order], dists[order]
    unique_ns, first_idx = np.unique(ns_s, return_index=True)
    closest_sv = sv_s[first_idx]
    closest_d = d_s[first_idx]

    x = np.minimum(size[unique_ns], size[closest_sv])
    thr = np.where(
        x > min_region_size,
        min_contrast,
        min_contrast * np.exp(alpha * (min_region_size - x))
    )

    is_component = closest_d <= min_contrast
    is_noise = (closest_d > min_contrast) & (closest_d <= thr)
    merge_mask = is_component | is_noise

    parent[unique_ns[merge_mask]] = closest_sv[merge_mask]
    noise[unique_ns[is_noise]] = True

    return parent, noise


def recompute_stats(label, flat_lab, n_new, noise_pixel_mask=None):
    fl = label.ravel()
    new_size = np.zeros(n_new, dtype=np.float64)
    np.add.at(new_size, fl, 1.0)

    if noise_pixel_mask is None:
        contribute = np.ones(fl.size, dtype=bool)
    else:
        contribute = ~noise_pixel_mask

    new_mu = np.zeros((n_new, 3), dtype=np.float64)
    new_n = np.zeros(n_new, dtype=np.float64)
    np.add.at(new_n, fl[contribute], 1.0)
    for c in range(3):
        np.add.at(new_mu[:, c], fl[contribute], flat_lab[contribute, c])
    new_mu /= np.maximum(new_n[:, None], 1.0)

    diffs = flat_lab[contribute] - new_mu[fl[contribute]]
    sq = (diffs ** 2).sum(axis=1)
    new_var = np.zeros(n_new, dtype=np.float64)
    np.add.at(new_var, fl[contribute], sq)
    new_var /= np.maximum(new_n, 1.0)

    return new_size, new_mu, new_var


def run_pyramid(color_rgb, max_levels=30,
                min_contrast=MIN_CONTRAST,
                min_region_size=MIN_REGION_SIZE,
                alpha=ALPHA,
                var_ksize=VAR_KSIZE):
    H, W = color_rgb.shape[:2]
    lab = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    flat_lab = lab.reshape(-1, 3)

    label = np.arange(H * W, dtype=np.int32).reshape(H, W)
    mu = flat_lab.copy()
    size = np.ones(H * W, dtype=np.float64)

    level0_var_map = local_lab_variance(lab, ksize=var_ksize).ravel()
    var = level0_var_map.copy()
    origin = np.arange(H * W, dtype=np.int32)
    noise_pixel = np.zeros(H * W, dtype=bool)

    history = []
    label_snapshots = []
    snapshot_levels = {0, 2, 5, 10}

    for level in range(max_levels):
        n_cells = int(label.max()) + 1
        if n_cells <= 1:
            break
        history.append((level, n_cells))

        if level in snapshot_levels:
            label_snapshots.append((level, label.copy()))

        adj_a, adj_b = build_adjacency(label, H, W)
        if adj_a.size == 0:
            break

        survivor = pick_survivors(n_cells, adj_a, adj_b, var)
        if survivor.all():
            break

        parent, noise_cells = link_to_survivors(
            n_cells, survivor, adj_a, adj_b, mu, size,
            min_contrast, min_region_size, alpha,
        )

        new_label = parent[label]
        unique, inv = np.unique(new_label, return_inverse=True)
        new_label = inv.reshape(H, W).astype(np.int32)

        if len(unique) == n_cells:
            break

        new_noise_pixel = noise_pixel | noise_cells[label.ravel()]
        label = new_label
        noise_pixel = new_noise_pixel
        origin = origin[unique]

        n_new = int(label.max()) + 1
        size, mu, internal_var = recompute_stats(
            label, flat_lab, n_new, noise_pixel_mask=noise_pixel
        )
        var = np.maximum(internal_var, level0_var_map[origin])

    return label, mu, history, label_snapshots


def adaptive_pyramid(path, max_levels=30, work_size=512,
                     min_contrast=MIN_CONTRAST,
                     min_region_size=MIN_REGION_SIZE,
                     alpha=ALPHA,
                     color_group_dist=COLOR_GROUP_DIST):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    original_fullres = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w = img.shape[:2]
    scale = work_size / max(h, w)
    color = cv2.resize(original_fullres,
                       (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_AREA)

    t0 = time.perf_counter()
    label, mu_color, history, label_snapshots = run_pyramid(
        color,
        max_levels=max_levels,
        min_contrast=min_contrast,
        min_region_size=min_region_size,
        alpha=alpha,
    )
    elapsed = time.perf_counter() - t0

    return color, original_fullres, label, mu_color, history, elapsed, label_snapshots


def group_by_color(label, mu_color_lab, counts,
                   min_px=MIN_GROUP_PX,
                   color_group_dist=COLOR_GROUP_DIST):
    nr = int(label.max()) + 1
    valid = np.where(counts >= min_px)[0]
    small = np.where(counts < min_px)[0]

    if len(valid) == 0:
        return {0: list(range(nr))}

    valid_sorted = valid[np.argsort(-counts[valid])]

    assigned = np.full(nr, -1, dtype=np.int32)
    seed_mu = []

    for rid in valid_sorted:
        if assigned[rid] != -1:
            continue
        gid = len(seed_mu)
        assigned[rid] = gid
        seed_mu.append(mu_color_lab[rid])
        for other in valid_sorted:
            if assigned[other] != -1:
                continue
            d = float(np.sqrt(((mu_color_lab[rid] - mu_color_lab[other]) ** 2).sum()))
            if d < color_group_dist:
                assigned[other] = gid

    seed_mu = np.array(seed_mu)

    for rid in small:
        d = np.sqrt(((seed_mu - mu_color_lab[rid]) ** 2).sum(axis=1))
        assigned[rid] = int(np.argmin(d))

    groups = {}
    for rid in range(nr):
        g = int(assigned[rid])
        groups.setdefault(g, []).append(rid)

    return groups


GROUP_COLORS = [
    (220, 20, 60), (30, 144, 255), (50, 205, 50),
    (255, 165, 0), (148, 0, 211), (0, 206, 209),
    (255, 215, 0), (255, 105, 180), (0, 128, 0),
    (255, 69, 0), (70, 130, 180), (210, 105, 30),
]


def show_pyramid_structure(color, label_snapshots, save_path=None):
    """
    Shows the region label map at several pyramid levels side by side.
    Each panel is one snapshot, colored so each region gets a distinct color.
    Pass save_path='figures/pyramid_structure.pdf' to save for the thesis.
    """
    n = len(label_snapshots)
    if n == 0:
        print("No snapshots to show.")
        return

    fig, axes = plt.subplots(1, n, figsize=(n * 3.5, 3.5))
    if n == 1:
        axes = [axes]

    for ax, (level, label) in zip(axes, label_snapshots):
        n_regions = int(label.max()) + 1
        colored = label.astype(float) / max(n_regions - 1, 1)
        ax.imshow(colored, cmap='tab20', interpolation='nearest')
        ax.set_title(f'Level {level}\n({n_regions} regions)', fontsize=9)
        ax.axis('off')

    fig.suptitle('Pyramid levels: regions merge as level increases', fontsize=11)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Saved to {save_path}")

    plt.show()


def show_pyramid_groups(color, original_fullres, label, mu_color_lab, history,
                        elapsed=None,
                        min_px=MIN_GROUP_PX,
                        color_group_dist=COLOR_GROUP_DIST):
    H, W = label.shape
    nr = int(label.max()) + 1
    fl = label.ravel()

    mean_rgb = np.zeros((nr, 3), dtype=np.float64)
    counts = np.zeros(nr, dtype=np.float64)
    for c in range(3):
        ch = color[:, :, c].astype(np.float64).ravel()
        np.add.at(mean_rgb[:, c], fl, ch)
    np.add.at(counts, fl, 1.0)
    mean_rgb /= np.maximum(counts[:, None], 1)

    print(f"\nPyramid finished: {nr} regions")
    if elapsed is not None:
        print(f"Time elapsed: {elapsed:.2f}s")

    groups = group_by_color(label, mu_color_lab, counts,
                            min_px=min_px,
                            color_group_dist=color_group_dist)
    print(f"Color groups: {len(groups)}")

    def brightness(region_ids):
        total = sum(counts[r] for r in region_ids)
        return sum(mean_rgb[r].mean() * counts[r] for r in region_ids) / max(total, 1)

    sorted_groups = sorted(groups.values(), key=brightness)

    title_suffix = f"  ({elapsed:.2f}s)" if elapsed is not None else ""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(color)
    ax[0].set_title('Original (working size)')
    ax[0].axis('off')
    if history:
        ax[1].plot([h[0] for h in history], [h[1] for h in history], 'b-o')
    ax[1].set_title(f'Convergence{title_suffix}')
    ax[1].set_xlabel('Level')
    ax[1].set_ylabel('Number of regions')
    plt.tight_layout()
    plt.show()

    cols = 4
    rows = max(1, (len(sorted_groups) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    fig.suptitle(f'Color groups ({len(sorted_groups)}) - darkest to brightest', fontsize=13)
    axes = np.atleast_2d(axes)

    for idx, region_ids in enumerate(sorted_groups):
        mask = np.isin(fl, region_ids).reshape(H, W)
        canvas = np.full_like(color, 255)
        canvas[mask] = color[mask]
        total_px = sum(counts[r] for r in region_ids)
        dom_rgb = sum(mean_rgb[r] * counts[r] for r in region_ids) / max(total_px, 1)
        hex_col = '#{:02x}{:02x}{:02x}'.format(*dom_rgb.astype(np.uint8))
        r, c = idx // cols, idx % cols
        axes[r, c].imshow(canvas)
        axes[r, c].set_title(f'Group {idx+1}  {hex_col}\n{int(total_px)} px', fontsize=8)
        axes[r, c].axis('off')
    for idx in range(len(sorted_groups), rows * cols):
        axes[idx // cols, idx % cols].axis('off')
    plt.tight_layout()
    plt.show()

    combined_coded = np.zeros_like(color)
    combined_flat = np.zeros_like(color)
    for idx, region_ids in enumerate(sorted_groups):
        mask = np.isin(fl, region_ids).reshape(H, W)
        gc = GROUP_COLORS[idx % len(GROUP_COLORS)]
        combined_coded[mask] = gc
        for rid in region_ids:
            rm = (label == rid)
            combined_flat[rm] = mean_rgb[rid].astype(np.uint8)
    combined_flat = cv2.bilateralFilter(combined_flat.astype(np.uint8),
                                        d=9, sigmaColor=75, sigmaSpace=75)
    boundary = np.zeros((H, W), dtype=bool)
    boundary[:, :-1] |= (label[:, :-1] != label[:, 1:])
    boundary[:-1, :] |= (label[:-1, :] != label[1:, :])
    boundaries_img = color.copy()
    boundaries_img[boundary] = [255, 0, 0]

    fig, ax = plt.subplots(1, 4, figsize=(24, 6))
    ax[0].imshow(original_fullres)
    ax[0].set_title('Original')
    ax[0].axis('off')
    ax[1].imshow(combined_coded)
    ax[1].set_title('Color-coded groups')
    ax[1].axis('off')
    ax[2].imshow(combined_flat)
    ax[2].set_title('Flat simplified')
    ax[2].axis('off')
    ax[3].imshow(boundaries_img)
    ax[3].set_title('Region boundaries')
    ax[3].axis('off')
    plt.tight_layout()
    plt.show()


def parse_args():
    p = argparse.ArgumentParser(
        description='Segment a color image with an adaptive pyramid.')
    p.add_argument('image', help='path to the image')
    p.add_argument('--min-contrast', type=float, default=10)
    p.add_argument('--min-region-size', type=float, default=15)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--work-size', type=int, default=768,
                   help='longest side in pixels while processing')
    p.add_argument('--color-group-dist', type=float, default=25)
    p.add_argument('--min-px', type=int, default=100,
                   help='smallest region that can start a color group')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    color, original_fullres, label, mu_color_lab, history, elapsed, label_snapshots = adaptive_pyramid(
        args.image,
        min_contrast=args.min_contrast,
        min_region_size=args.min_region_size,
        alpha=args.alpha,
        work_size=args.work_size,
    )

    show_pyramid_structure(color, label_snapshots)

    show_pyramid_groups(color, original_fullres, label, mu_color_lab, history,
                        elapsed=elapsed,
                        color_group_dist=args.color_group_dist,
                        min_px=args.min_px)
