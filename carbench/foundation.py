"""NVIDIA Kumo and Prior Labs TabPFN-3. Download and verify before timing."""

from time import perf_counter as clock
import warnings, hashlib
from pathlib import Path
import pandas as pd
import torch, sdm
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.finetuning.finetuned_regressor import FinetunedTabPFNRegressor
from huggingface_hub import hf_hub_download
from .data import encode, cats, features
from .evaluate import Result, prices, measure

checksums = {
    "small": "fc672f536501d64356036050ac2acea7e46927f7b9ad38366abe048f88e7d423",
    "medium": "daa6a17420b5aed231007e5d2f9c712abe093b4f94b3e1189b178947a95fb725",
    "large": "745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421",
    "v3": "311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301",
}


def checkpoint(repo, filename, revision, key):
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision, token=False)
    with open(path, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == checksums[key]
    print(f"{key:7} {Path(path).stat().st_size/1e6:6.1f} MB   verified")
    return path


def run_kumo(fold, scale, config, repeats=0):
    """Run a frozen, local Kumo checkpoint on a prepared split."""
    start = clock()
    model = sdm.models.KumoTabular(task="regression", size=scale, device="cpu")
    context, query = fold.X_dev, fold.X_test.copy()
    for col in cats:
        query.loc[~query[col].isin(context[col]), col] = "__unseen__"
    table = sdm.TableTensor.from_pandas(
        df=pd.concat([context, query], ignore_index=True),
        stypes={c: "categorical" if c in cats else "numerical" for c in features},
        device="cpu",
    )
    labels = sdm.TableTensor.from_pandas(
        df=pd.DataFrame({"target": fold.y_dev}), stypes={"target": "numerical"}, device="cpu"
    )

    def infer():
        with torch.inference_mode():
            q = model(
                x_context=table[: len(context)],
                y_context=labels,
                x_query=table[len(context) :],
                num_estimators=config.members,
                estimator_batch_size=1,
                generator=torch.Generator().manual_seed(config.seed),
            )
            assert q.numerical.shape == (len(query), 999)
            return prices(q.numerical.mean(-1).cpu().numpy())

    ready = clock()
    pred, seconds, runs = measure(infer, repeats)
    count = sum(w.numel() for w in model.parameters())
    return Result(
        "Kumo " + scale.title(),
        "In-context",
        pred,
        ready - start,
        0.0,
        0.0,
        seconds,
        len(features),
        f"{count/1e6:.1f}M weights × {config.members} passes",
        parameters=count,
        warm_times=runs,
    )


def run_pfn(fold, config, checkpoint_path, tune=False):
    """Use the same category map, checkpoint and final ensemble size in both branches."""
    start = clock()
    _, left, right = encode("codes", fold.X_dev, fold.X_test)
    opts = dict(model_path=checkpoint_path, categorical_features_indices=list(range(len(cats))))
    if tune:
        estimator = FinetunedTabPFNRegressor(
            model_version=ModelVersion.V3,
            device="cpu",
            epochs=config.finetune_epochs,
            learning_rate=1e-5,
            weight_decay=0.01,
            grad_clip_value=1.0,
            validation_split_ratio=None,
            early_stopping=False,
            use_lr_scheduler=False,
            n_finetune_ctx_plus_query_samples=512,
            n_estimators_finetune=1,
            n_estimators_validation=1,
            n_estimators_final_inference=config.members,
            use_fixed_preprocessing_seed=False,
            random_state=config.seed,
            extra_regressor_kwargs=opts,
        )
    else:
        estimator = TabPFNRegressor.create_default_for_version(
            ModelVersion.V3,
            n_estimators=config.members,
            device="cpu",
            random_state=config.seed,
            fit_mode="fit_preprocessors",
            ignore_pretraining_limits=True,
            **opts,
        )
    ready = clock()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="`output_dir` is not set.*")
        estimator.fit(left, fold.y_dev)
    fitted = clock()
    pred, seconds, _ = measure(lambda: prices(estimator.predict(right, output_type="mean")))
    base = estimator.finetuned_inference_regressor_ if tune else estimator
    count = sum(w.numel() for w in base.model_.parameters())
    return Result(
        "TabPFN-3 + AdamW" if tune else "TabPFN-3",
        "Fine-tuned" if tune else "In-context",
        pred,
        (ready if tune else fitted) - start,
        0.0,
        fitted - ready if tune else 0.0,
        seconds,
        left.shape[1],
        f"{count/1e6:.1f}M weights × {config.members} passes",
        parameters=count,
    )
