from typing import Callable, Union

import numpy as np
import torch
from evenet.utilities.diffusion_sampler import DDIMSampler
from evenet.utilities.debug_tool import debug_nonfinite_batch
from functools import partial

import matplotlib.pyplot as plt
from evenet.network.loss.generation import loss as gen_loss
from evenet.utilities.debug_tool import time_decorator
from typing import Dict
import copy
import re
from scipy.spatial.distance import jensenshannon
from evenet.network.metrics.generation_stats import (
    EventSummaryVectorizer,
    GaussianMoments,
    TargetVectorizer,
    is_angle,
    ResidualStats,
    wasserstein1_from_histograms,
)
import logging


logger = logging.getLogger(__name__)

class GenerationMetrics:
    """Generation quality, accumulated over an evaluation epoch.

    Population level, every target: per-feature histograms, from which the
    Jensen-Shannon divergence and the 1-D Wasserstein distance (W1, in the
    stored feature units, e.g. log1p(pt)) are computed per class.

    Event level, supervised ("neutrino"/invisible) generation only (generated
    slot k is compared with true slot k): Pearson correlation and residual
    bias/resolution of ``generated - truth`` per feature and class, pooled
    over slots or per slot (``invisible_slot_metrics``). The targets need not
    be neutrinos: any per-slot quantities defined in event_info work.

    Masked point-cloud generation (only when the current stage trains with
    ``noise_prob < 1``): a random fraction ``noise_prob`` of the objects is
    hidden and generated given the visible ones; the hidden objects are paired
    with their true objects (JSD, W1, Pearson, bias, resolution), and the event
    summaries of visible + generated objects enter the FPD.

    Joint: Fréchet physics distance (FPD) per class (and ``all``) between truth and
    generated events, on (px, py, pz) of all target slots (or their
    standardized raw features when they are not pt/eta/phi), and, for the
    point cloud, on permutation-invariant event summaries (HT, leading pT,
    total mass, ...), since a fully generated object has no true partner.
    """

    def __init__(
            self, device, class_names,
            sequential_feature_names,
            invisible_feature_names,
            target_global_names, target_global_index, target_event_index,
            hist_xmin=-15, hist_xmax=15, num_bins=60,
            global_generation=False,
            point_cloud_generation=False,
            neutrino_generation=False,
            use_generation_result=False,
            special_bin_configs: dict[str, list] = None,
            invisible_slot_metrics: str = "pooled",
    ):

        self.sampler = DDIMSampler(device)
        self.device = device

        self.global_generation = global_generation
        self.point_cloud_generation = point_cloud_generation
        self.neutrino_generation = neutrino_generation
        self.use_generation_result = use_generation_result

        # Default values for histogram
        self.num_bins = num_bins
        self.hist_xmin = hist_xmin
        self.hist_xmax = hist_xmax

        self.sequential_feature_names = sequential_feature_names
        self.invisible_feature_names = invisible_feature_names
        self.target_global_names = target_global_names
        self.target_global_index = target_global_index
        self.target_event_index = target_event_index

        self.bins = np.linspace(self.hist_xmin, self.hist_xmax, self.num_bins + 1)
        self.bin_centers = 0.5 * (self.bins[:-1] + self.bins[1:])

        self.num_classes = len(class_names)
        self.class_names = class_names

        self.histogram = dict()
        self.truth_histogram = dict()

        self.histogram_2d = dict()
        self.pearson_stats = dict()

        self.residuals = ResidualStats()
        self.moments = GaussianMoments()
        if invisible_slot_metrics not in ("pooled", "per_slot", "both"):
            raise ValueError("invisible_slot_metrics must be pooled, per_slot or both")
        # pooled: one entry per feature over all target slots (identical slots,
        # e.g. neutrinos); per_slot: one entry per slot and feature
        # (<feature>_slot<k>), for slots that mean different things.
        self.invisible_slot_metrics = invisible_slot_metrics
        self.neutrino_vectors = TargetVectorizer(invisible_feature_names)
        self.event_summaries = EventSummaryVectorizer(sequential_feature_names, target_event_index)

        self.special_bins = dict()
        self.special_bins_centers = dict()
        if special_bin_configs is not None:
            for name, special_bins in special_bin_configs.items():
                self.special_bins[name] = np.linspace(special_bins[1], special_bins[2], special_bins[0])
                self.special_bins_centers[name] = 0.5 * (self.special_bins[name][:-1] + self.special_bins[name][1:])

    @time_decorator(name="[Generation] update metrics")
    def update(
            self,
            model,
            input_set,
            num_steps_global=20,
            num_steps_point_cloud=40,
            num_steps_neutrino=40,
            eta=1.0,
            schedules: Union[None, dict] = None,
            progressive_params: Union[None, dict] = None,
    ):
        model.eval()

        predict_distribution = dict()
        truth_distribution = dict()
        process_id = input_set['classification'] if 'classification' in input_set else torch.zeros_like(
            input_set['conditions_mask']).long()  # (batch_size, 1)
        masking = dict()
        vector_sets = dict()

        do_recon = True
        do_truth = True
        if schedules is not None:
            do_recon = schedules.get('generation', False)
            do_truth = schedules.get('neutrino_generation', False)

        if self.global_generation:
            ####################################
            ##  Step 1: Generate num vectors  ##
            ####################################

            predict_for_global = partial(
                model.predict_diffusion_vector,
                cond_x=input_set,
                mode="global"
            )

            data_shape = [input_set['num_sequential_vectors'].shape[0], 1 + len(self.target_global_names)]
            generated_distribution = self.sampler.sample(
                data_shape=data_shape,
                pred_fn=predict_for_global,
                normalize_fn=None,
                num_steps=num_steps_global,
                eta=eta,
                use_tqdm=False,
                process_name=f"Global",
            )

            generated_num_sequential_vectors = generated_distribution[..., 0]
            generated_num_sequential_vectors = model.num_point_cloud_normalizer.denormalize(
                generated_num_sequential_vectors)

            predict_distribution["num_vectors"] = torch.floor(generated_num_sequential_vectors.flatten() + 0.5)
            truth_distribution["num_vectors"] = input_set['num_sequential_vectors'].flatten()

            if len(self.target_global_names) > 0:
                generated_global = generated_distribution[..., 1:]
                generated_global = model.global_normalizer.denormalize(generated_global, index=self.target_global_index)
                for idx, name in enumerate(self.target_global_names):
                    predict_distribution[f"global-{name}"] = generated_global[..., idx].flatten()
                    truth_distribution[f"global-{name}"] = (
                        input_set['conditions'][..., self.target_global_index[idx]]).flatten()

                if self.use_generation_result:
                    input_set = copy.deepcopy(input_set)
                    input_set['conditions'][..., self.target_global_index] = generated_global

        if self.point_cloud_generation and do_recon:
            ####################################
            ##  Step 2: Generate point cloud  ##
            ####################################

            data_shape = input_set['x'].shape
            process_id = input_set['classification'] if 'classification' in input_set else torch.zeros_like(
                input_set['conditions_mask']).long()  # (batch_size, 1)

            predict_for_point_cloud = partial(
                model.predict_diffusion_vector,
                mode="event",
                cond_x=input_set,
                noise_mask=input_set["x_mask"].unsqueeze(-1)  # [B, T, 1] to match noise x
            )  # TODO: add stuff from previous step.

            generated_distribution = self.sampler.sample(
                data_shape=data_shape,
                pred_fn=predict_for_point_cloud,
                normalize_fn=model.sequential_normalizer,
                eta=eta,
                num_steps=num_steps_point_cloud,
                noise_mask=input_set["x_mask"].unsqueeze(-1),  # [B, T, 1] to match noise x
                use_tqdm=False,
                process_name=f"PointCloud",
            )

            if self.event_summaries.available:
                vector_sets["point cloud"] = (
                    self.event_summaries, generated_distribution, input_set["x"], input_set["x_mask"],
                )

            for i in range(data_shape[-1]):
                if i in self.target_event_index:
                    masking[f"point cloud-{self.sequential_feature_names[i]}"] = input_set["x_mask"]
                    predict_distribution[f"point cloud-{self.sequential_feature_names[i]}"] = generated_distribution[
                        ..., i]
                    truth_distribution[f"point cloud-{self.sequential_feature_names[i]}"] = input_set['x'][..., i]


        noise_prob = float((progressive_params or {}).get("noise_prob", 1.0))
        if self.point_cloud_generation and do_recon and noise_prob < 1.0:
            ######################################################
            ##  Step 2b: Masked generation (noise_prob < 1)     ##
            ######################################################
            # Hide objects with the training probability, generate only those
            # given the visible ones, and compare each with its true object.
            x_mask = input_set["x_mask"].unsqueeze(-1).float()  # (B, L, 1)
            hidden = (torch.rand_like(x_mask) < noise_prob).float() * x_mask
            attn_mask = None
            if float((progressive_params or {}).get("reco_attn_mask", 0.0)) > 0.5:
                is_noise_padding_query = hidden.squeeze(-1).bool() | ~x_mask.squeeze(-1).bool()
                attn_mask = (~is_noise_padding_query[:, :, None]) & is_noise_padding_query[:, None, :]
            known_x = model.sequential_normalizer(x=input_set["x"], mask=x_mask)

            generated_masked = self.sampler.sample(
                data_shape=input_set["x"].shape,
                pred_fn=partial(
                    model.predict_diffusion_vector,
                    mode="event",
                    cond_x=input_set,
                    noise_mask=x_mask,
                    known_x=known_x,
                    hidden_mask=hidden,
                    attn_mask=attn_mask,
                ),
                normalize_fn=model.sequential_normalizer,
                eta=eta,
                num_steps=num_steps_point_cloud,
                noise_mask=x_mask,
                use_tqdm=False,
                process_name="MaskedPointCloud",
            )
            hidden_objects = hidden.squeeze(-1).bool()
            for i in self.target_event_index:
                name = f"masked-{self.sequential_feature_names[i]}"
                masking[name] = hidden_objects
                predict_distribution[name] = generated_masked[..., i]
                truth_distribution[name] = input_set["x"][..., i]
            if self.event_summaries.available:
                # Whole event: visible objects as measured, hidden ones generated.
                combined = torch.where(hidden.bool(), generated_masked, input_set["x"])
                vector_sets["masked"] = (
                    self.event_summaries, combined, input_set["x"], input_set["x_mask"],
                )

        if self.neutrino_generation and do_truth:
            #####################################
            ## Generate invisible point cloud  ##
            #####################################

            data_shape = input_set['x_invisible'].shape
            process_id = input_set['classification'] if 'classification' in input_set else torch.zeros_like(
                input_set['conditions_mask'].flatten()).long()  # (batch_size, 1)

            predict_for_neutrino = partial(
                model.predict_diffusion_vector,
                mode="neutrino",
                cond_x=input_set,
                noise_mask=input_set["x_invisible_mask"].unsqueeze(-1)  # [B, T, 1] to match noise x
            )

            generated_distribution = self.sampler.sample(
                data_shape=data_shape,
                pred_fn=predict_for_neutrino,
                normalize_fn=model.invisible_normalizer,
                eta=eta,
                num_steps=num_steps_neutrino,
                use_tqdm=False,
                process_name=f"Neutrino",
                # remove_padding=(getattr(model, "invisible_padding", 0) > 0),
                remove_padding=False,
            )

            if self.neutrino_vectors.available:
                vector_sets["neutrino"] = (
                    self.neutrino_vectors, generated_distribution, input_set["x_invisible"],
                    input_set["x_invisible_mask"],
                )

            invisible_mask = input_set["x_invisible_mask"]
            for i in range(data_shape[-1]):
                feature = self.invisible_feature_names[i]
                if self.invisible_slot_metrics in ("pooled", "both"):
                    masking[f"neutrino-{feature}"] = invisible_mask
                    predict_distribution[f"neutrino-{feature}"] = generated_distribution[..., i]
                    truth_distribution[f"neutrino-{feature}"] = input_set['x_invisible'][..., i]
                if self.invisible_slot_metrics in ("per_slot", "both"):
                    for slot in range(data_shape[1]):
                        name = f"neutrino-{feature}_slot{slot}"
                        masking[name] = invisible_mask[:, slot]
                        predict_distribution[name] = generated_distribution[:, slot, i]
                        truth_distribution[name] = input_set['x_invisible'][:, slot, i]

        process_id = process_id.flatten().detach().cpu().numpy()

        for distribution_name, distribution in predict_distribution.items():
            hist_bins, _ = self._bins_for(distribution_name)
            num_bins = len(hist_bins) - 1
            paired = distribution_name.startswith(PAIRED_PREFIXES)

            if distribution_name not in self.histogram:
                for store in (self.histogram, self.truth_histogram):
                    store[distribution_name] = {name: np.zeros(num_bins) for name in self.class_names}
                if paired:
                    self.histogram_2d[distribution_name] = {
                        name: np.zeros((num_bins, num_bins)) for name in self.class_names
                    }
                    self.pearson_stats[distribution_name] = {
                        name: {'sum_x': 0.0, 'sum_y': 0.0, 'sum_xx': 0.0, 'sum_yy': 0.0, 'sum_xy': 0.0, 'n': 0}
                        for name in self.class_names
                    }

            # One device-to-host copy per distribution; classes are split on the host.
            pred_all = distribution.detach().float().cpu().numpy()
            truth_all = truth_distribution[distribution_name].detach().float().cpu().numpy()
            mask_all = None
            if distribution_name in masking and distribution.size() == masking[distribution_name].size():
                mask_all = masking[distribution_name].detach().bool().cpu().numpy()
            truth_all = truth_all.reshape(pred_all.shape) if truth_all.size == pred_all.size else truth_all

            for class_index, class_name in enumerate(self.class_names):
                class_mask = process_id == class_index
                if not class_mask.any():
                    continue
                if mask_all is not None:
                    total_mask = mask_all[class_mask].flatten()
                    pred = pred_all[class_mask].flatten()[total_mask]
                    truth = truth_all[class_mask].flatten()[total_mask]
                else:
                    pred = pred_all[class_mask].flatten()
                    truth = truth_all[class_mask].flatten()

                self.histogram[distribution_name][class_name] += np.histogram(pred, bins=hist_bins)[0]
                self.truth_histogram[distribution_name][class_name] += np.histogram(truth, bins=hist_bins)[0]

                if not paired:
                    continue
                self.histogram_2d[distribution_name][class_name] += np.histogram2d(
                    pred, truth, bins=[hist_bins, hist_bins])[0]
                stats = self.pearson_stats[distribution_name][class_name]
                stats['sum_x'] += pred.sum()
                stats['sum_y'] += truth.sum()
                stats['sum_xx'] += (pred ** 2).sum()
                stats['sum_yy'] += (truth ** 2).sum()
                stats['sum_xy'] += (pred * truth).sum()
                stats['n'] += pred.shape[0]
                self.residuals.update(
                    f"{distribution_name}|{class_name}", pred, truth,
                    periodic=is_angle(_split_name(_base_name(distribution_name))[1]),
                )

        for target, (vectorize, generated, truth, mask) in vector_sets.items():
            generated = generated.detach().float().cpu().numpy()
            truth = truth.detach().float().cpu().numpy()
            mask = mask.detach().bool().cpu().numpy().reshape(generated.shape[:2])
            generated_vectors = vectorize(generated, mask)
            truth_vectors = vectorize(truth, mask)
            # Per class, plus "all": every event in one Gaussian, a single headline number.
            self.moments.update(f"{target}|all", "generated", generated_vectors)
            self.moments.update(f"{target}|all", "truth", truth_vectors)
            for class_index, class_name in enumerate(self.class_names):
                class_mask = process_id == class_index
                if not class_mask.any():
                    continue
                key = f"{target}|{class_name}"
                self.moments.update(key, "generated", generated_vectors[class_mask])
                self.moments.update(key, "truth", truth_vectors[class_mask])

    def reset(self):
        self.histogram = dict()
        self.truth_histogram = dict()

        self.histogram_2d = dict()
        self.pearson_stats = dict()
        self.residuals.reset()
        self.moments.reset()

    def reduce_across_gpus(self):
        if not torch.distributed.is_initialized():
            return

        # Helper function to reduce a nested dict
        def reduce_nested_histogram(nested_hist, dtype=torch.long):
            for name_, hist_group in nested_hist.items():
                for class_name_, data in hist_group.items():
                    tensor_ = torch.tensor(data, dtype=dtype, device=self.device)
                    torch.distributed.all_reduce(tensor_, op=torch.distributed.ReduceOp.SUM)
                    nested_hist[name_][class_name_] = tensor_.cpu().numpy()

        reduce_nested_histogram(self.histogram, dtype=torch.long)
        reduce_nested_histogram(self.truth_histogram, dtype=torch.long)
        reduce_nested_histogram(self.histogram_2d, dtype=torch.long)

        for name, stats_group in self.pearson_stats.items():
            for class_name, stats in stats_group.items():
                for key in ['sum_x', 'sum_y', 'sum_xx', 'sum_yy', 'sum_xy', 'n']:
                    tensor = torch.tensor(stats[key], dtype=torch.float64, device=self.device)
                    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
                    stats[key] = tensor.item()

        self.residuals.reduce(self.device)
        self.moments.reduce(self.device)

    def plot_histogram_func(
            self,
            truth_histogram,
            histogram,
            bin_widths,
            bin_centers,
    ):

        colors = [
            "#40B0A6", "#6D8EF7", "#6E579A", "#A38E89", "#A5C8DD",
            "#CD5582", "#E1BE6A", "#E1BE6A", "#E89A7A", "#EC6B2D"
        ]

        fig, ax = plt.subplots()

        jsd = dict()
        for cls, cls_name in enumerate(self.class_names):
            # Plot training histogram (bars)
            counts = histogram[cls_name]
            if np.sum(counts) > 0:
                density = counts / (np.sum(counts) * bin_widths)
                color = colors[cls % len(colors)]
                label = f"{cls_name} (Pred)"
                plt.plot(
                    bin_centers,
                    density,
                    color=color,
                    label=label,
                    linestyle='--',
                    marker='o',
                    linewidth=2,
                    markersize=6
                )
            truth_counts = truth_histogram[cls_name]
            if np.sum(truth_counts) > 0:
                truth_density = truth_counts / (np.sum(truth_counts) * bin_widths)
                color = colors[cls % len(colors)]
                label = f"{cls_name} (Truth)"
                plt.bar(
                    bin_centers,
                    truth_density,
                    width=bin_widths,
                    color=color,
                    alpha=0.7,
                    label=f"{cls_name} (Truth)", edgecolor=color, fill=False
                )

            if (np.sum(counts) > 0) and (np.sum(truth_counts) > 0):
                p = truth_counts / np.sum(truth_counts)
                q = counts / np.sum(counts)
                jsd[cls_name] = (jensenshannon(p, q))

        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.legend()
        # plt.show()

        return fig, jsd

    def plot_histogram2d_func(self, histogram2d, x_centers, y_centers, title="2D Histogram"):
        fig, ax = plt.subplots()
        X, Y = np.meshgrid(x_centers, y_centers, indexing="ij")
        pcm = ax.pcolormesh(X, Y, histogram2d, shading='auto', cmap='viridis')
        fig.colorbar(pcm, ax=ax, label="Counts")
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Truth')
        ax.set_title(title)
        return fig

    def _bins_for(self, name):
        name = _base_name(name)  # per-slot entries use the feature's bins
        if name.startswith("masked-"):  # same binning as the fully generated point cloud
            name = "point cloud-" + name[len("masked-"):]
        if name in self.special_bins:
            return self.special_bins[name], self.special_bins_centers[name]
        return self.bins, self.bin_centers

    def export_arrays(self) -> dict:
        """Plot data after the GPU reduction: generated vs true histograms per
        distribution and process (rows follow ``generation/classes``), the bin
        edges, and generated-vs-true 2-D maps where events are paired."""
        out = {}
        for name, per_class in self.histogram.items():
            bins, _ = self._bins_for(name)
            key = f"generation/{name}"
            out[f"{key}/generated"] = np.stack([per_class[c] for c in self.class_names]).astype(np.float32)
            out[f"{key}/truth"] = np.stack([self.truth_histogram[name][c] for c in self.class_names]).astype(np.float32)
            out[f"{key}/bins"] = np.asarray(bins, dtype=np.float32)
            if name in self.histogram_2d:
                out[f"{key}/hist2d"] = np.stack([self.histogram_2d[name][c] for c in self.class_names]).astype(np.float32)
        if out:
            out["generation/classes"] = np.array([str(c) for c in self.class_names])
        return out

    def plot_histogram(self):
        """Figures only: truth vs generated per feature, and 2-D maps for neutrinos."""
        figs = dict()
        for name in self.histogram:
            bins, bin_centers = self._bins_for(name)
            figs[f"{name}-1d"], _ = self.plot_histogram_func(
                self.truth_histogram[name],
                self.histogram[name],
                bin_widths=np.diff(bins),
                bin_centers=bin_centers,
            )
            for class_name in self.histogram_2d.get(name, {}):
                if self.histogram[name][class_name].sum() == 0:
                    continue
                figs[f"2D_{name}_{class_name}"] = self.plot_histogram2d_func(
                    self.histogram_2d[name][class_name],
                    x_centers=bin_centers,
                    y_centers=bin_centers,
                    title=f"2D Histogram {name} - {class_name}"
                )
        return figs

    def summary(self) -> dict[str, float]:
        """All scalars, keyed ``<category>/<quantity>/<feature>-<class>``."""
        results = dict()

        for name in self.histogram:
            category, feature = _split_name(name)
            bins, _ = self._bins_for(name)
            for class_name in self.class_names:
                generated = self.histogram[name][class_name]
                truth = self.truth_histogram[name][class_name]
                if generated.sum() <= 0 or truth.sum() <= 0:
                    continue
                tag = f"{feature}-{class_name}"
                results[f"{category}/jsd/{tag}"] = float(
                    jensenshannon(truth / truth.sum(), generated / generated.sum()))
                results[f"{category}/w1/{tag}"] = wasserstein1_from_histograms(truth, generated, bins)

        for name, groups in self.pearson_stats.items():
            category, feature = _split_name(name)
            for class_name, stats in groups.items():
                n = stats['n']
                if n < 2:
                    continue
                numerator = n * stats['sum_xy'] - stats['sum_x'] * stats['sum_y']
                denominator = np.sqrt(
                    max(n * stats['sum_xx'] - stats['sum_x'] ** 2, 0.0)
                    * max(n * stats['sum_yy'] - stats['sum_y'] ** 2, 0.0)
                )
                results[f"{category}/pearson/{feature}-{class_name}"] = (
                    float(numerator / denominator) if denominator > 0 else 0.0
                )

        for key, (bias, resolution) in self.residuals.compute().items():
            name, class_name = key.split("|", 1)
            category, feature = _split_name(name)
            results[f"{category}/bias/{feature}-{class_name}"] = bias
            results[f"{category}/resolution/{feature}-{class_name}"] = resolution

        for key, value in self.moments.compute().items():
            target, class_name = key.split("|", 1)
            category, _ = _split_name(f"{target}-")
            results[f"{category}/fpd/{class_name}"] = value

        return {name: value for name, value in results.items() if value is not None}


_CATEGORIES = {
    "neutrino-": "generation-invisible",
    "point cloud-": "generation-event",
    "masked-": "generation-masked",
    "global-": "generation-global",
}
# Generated and true values correspond one-to-one (event-level metrics apply).
PAIRED_PREFIXES = ("neutrino-", "masked-")


_SLOT_SUFFIX = re.compile(r"_slot\d+$")


def _base_name(name: str) -> str:
    """``neutrino-eta_slot1`` -> ``neutrino-eta``."""
    return _SLOT_SUFFIX.sub("", name)


def _split_name(name: str) -> tuple[str, str]:
    for prefix, category in _CATEGORIES.items():
        if name.startswith(prefix):
            return category, name[len(prefix):]
    return "generation-global", name  # e.g. num_vectors


@time_decorator(name="[Generation] shared_step")
def shared_step(
        batch: Dict[str, torch.Tensor],
        outputs: Dict[str, torch.Tensor],
        gen_metrics: GenerationMetrics,
        model: torch.nn.Module,
        global_loss_scale: float,
        event_loss_scale: float,
        invisible_loss_scale: float,
        device: torch.device,
        loss_head_dict: dict,
        num_steps_global=20,
        num_steps_point_cloud=100,
        num_steps_neutrino=100,
        diffusion_on: bool = False,
        invisible_padding: int = 0,
        update_metric: bool = True,
        event_weight: torch.Tensor = None,
        schedules: Union[None, dict] = None,
        debug_nonfinite: bool = True,
        progressive_params: Union[None, dict] = None,
):
    generation_loss = dict()

    global_gen_loss = torch.tensor(0.0, device=device, requires_grad=True)
    recon_gen_loss = torch.tensor(0.0, device=device, requires_grad=True)
    truth_gen_loss = torch.tensor(0.0, device=device, requires_grad=True)
    for generation_target, generation_result in outputs.items():
        feature_dim = generation_result["vector"].shape[-1]
        if generation_target == "point_cloud":
            masking = generation_result["mask"]
        elif generation_target == "neutrino":
            masking = generation_result["mask"] # (B, N, 1)

            if invisible_padding > 0:
                B, N, _ = masking.shape
                # Expand to (B, N, F), with True for real features, False for padded ones
                masking = masking.expand(B, N, feature_dim).clone()
                masking[:, :, -invisible_padding:] = False  # mask out padded features
                feature_dim = 1
        elif generation_target == "num_point_cloud":
            masking = None
            feature_dim = None
        else:
            masking = None
            feature_dim = None

        generation_loss[generation_target] = gen_loss(
            predict=generation_result["vector"],
            target=generation_result["truth"],
            mask=masking,
            feature_dim=feature_dim,
            event_weight=event_weight
        )

        if debug_nonfinite:
            debug_nonfinite_batch(
                {
                    "predict": generation_result["vector"],
                    "truth": generation_result["truth"],
                    "mask": masking,
                    "weight": event_weight,
                },
                batch_dim=0,  # change if your batch axis differs
                name=f"gen/{generation_target}",
                logger=logger,
            )

        # if generation loss is nan, then print all details
        if debug_nonfinite and torch.isnan(generation_loss[generation_target]):
            logger.warning(
                f"NaN in generation loss for {generation_target} "
                f"predict: {generation_result['vector']}, truth: {generation_result['truth']}, "
            )

            generation_loss[generation_target] = 0.0

        if generation_target == "global":
            global_gen_loss = global_gen_loss + generation_loss[generation_target]
            loss_head_dict["generation-global"] = global_gen_loss
        elif generation_target == "neutrino":
            truth_gen_loss = truth_gen_loss + generation_loss[generation_target]
            loss_head_dict["generation-truth"] = truth_gen_loss

        elif generation_target == "point_cloud":
            recon_gen_loss = recon_gen_loss + generation_loss[generation_target]
            loss_head_dict["generation-recon"] = recon_gen_loss

    # Once per batch: update() samples every enabled generation target itself.
    # (Calling it per target repeated all diffusion sampling and counted each
    # event several times in the histograms.)
    if diffusion_on and update_metric and outputs:
        gen_metrics.update(
            model=model,
            input_set=batch,
            num_steps_global=num_steps_global,
            num_steps_point_cloud=num_steps_point_cloud,
            num_steps_neutrino=num_steps_neutrino,
            schedules=schedules,
            progressive_params=progressive_params,
        )

    loss = (global_gen_loss * global_loss_scale + recon_gen_loss * event_loss_scale + truth_gen_loss * invisible_loss_scale) / len(
        outputs)
    # print(f"Training: {model.training}, loss scale: {event_loss_scale}, total sum: {torch.sum(masking) if masking is not None else masking}, Global loss: {global_gen_loss.item()}, Recon loss: {recon_gen_loss.item()}, Truth loss: {truth_gen_loss.item()}, loss: {loss.item()}")

    return loss, generation_loss


@time_decorator(name="[Generation] shared_epoch_end")

def _offer_plot_data(logger, arrays: dict) -> None:
    """Hand plot data (arrays) to loggers that keep it (``add_plot_data``)."""
    add = getattr(logger, "add_plot_data", None)
    if add is not None and arrays:
        add(arrays)

def shared_epoch_end(
        global_rank,
        metrics_valid: GenerationMetrics,
        metrics_train: GenerationMetrics,
        logger,
        make_figures: bool = True,
):
    """Reduce, log scalars (and figures if ``make_figures``) on rank 0, reset.

    Training-side metrics, when given, are reduced and reset only: the
    generation summary is reported for validation.
    """
    import wandb

    metrics_valid.reduce_across_gpus()
    if metrics_train:
        metrics_train.reduce_across_gpus()

    if global_rank == 0:
        _offer_plot_data(logger, metrics_valid.export_arrays())
        logger.log(metrics_valid.summary())
        if make_figures:
            for name, fig in metrics_valid.plot_histogram().items():
                if name.startswith("2D_"):
                    category, tag = _split_name(name[len("2D_"):])
                    tag = f"2D_{tag}"
                else:
                    category, tag = _split_name(name)
                logger.log({f"{category}/{tag}": wandb.Image(fig)})
                plt.close(fig)

    metrics_valid.reset()
    if metrics_train:
        metrics_train.reset()
