# src/ramis/pipeline.py
from __future__ import annotations
from typing import Tuple
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path, instantiate
from .utils import fix_seed
from .data.load_dataset import load_dataset
from .models.generative_models.ddpm import DDPM
from .agents.ddpm_trainer import DDPMTrainer
from .agents.task_model_trainer import TaskModelTrainer
from .data.utils import get_weighted_dataset, get_average_loss

# =========================
# Main pipeline
# =========================
def run_pipeline(cfg: DictConfig) -> None:
    print("=== CFG ===")
    print(OmegaConf.to_yaml(cfg))
    
    #with open(os.path.join(output_dir, "config.json"), "w") as f:
    #    json.dump(asdict(cfg), f, indent=2)
    fix_seed(cfg.random_seed)
    device = torch.device(cfg.device_str)
    output_dir = to_absolute_path(os.path.join(cfg.results_root, cfg.dataset_name))
    algo_output_dir = os.path.join(output_dir, cfg.algorithm_name)
    

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(algo_output_dir, exist_ok=True)

    # -------------------------
    # Path names
    # -------------------------
    pretrained_model_name =  f"{cfg.pretrained_model_name}"
    
    pretrained_model_path = os.path.join(output_dir,  f"{pretrained_model_name}.pt")
    pretrained_model_test_results_path = os.path.join(output_dir, f"test_results_{pretrained_model_name}.npy")

    model_name = f"{cfg.model_name}"
    model_path = os.path.join(algo_output_dir, model_name + ".pt")
    model_test_results_path = os.path.join(algo_output_dir, f"test_results_{model_name}.npy")

    pretrained_model_dataset_path = os.path.join(output_dir, f"{cfg.pretrain_dataset_filename}")
    base_dataset_path = os.path.join(output_dir, f"{cfg.base_dataset_filename}")
    importance_dataset_path = os.path.join(output_dir, f"{cfg.importance_dataset_filename}")

    generative_model_dataset_path = os.path.join(output_dir, f"{cfg.generative_model_dataset_filename}")

    # -------------------------
    # Dataset
    # -------------------------
    train_dl, test_dl = load_dataset(dataset_name=cfg.dataset_name, batch_size=cfg.batch_size, dataset_path=generative_model_dataset_path)


    # -------------------------
    # 1) Get Generative Model
    # -------------------------
    denoiser = instantiate(cfg.score_model)
    ddpm = DDPM(timesteps=cfg.timesteps, data_shape=tuple(cfg.data_shape), model=denoiser).to(device)

    ddpm_trainer = DDPMTrainer(
        learning_rate=cfg.learning_rate * 0.1,
        batch_size=cfg.batch_size,
        training_epoch=cfg.epochs,
        denoising_module=ddpm,
        train_data_loader=train_dl,
        test_data_loader=test_dl,
        timesteps=cfg.timesteps,
        device=str(device),
        directory=output_dir
    )

    if cfg.load_base_score:
        ddpm_trainer.load_model()
        
    if cfg.train_base_score:
        ddpm_trainer.train()
    
    if cfg.load_base_score:
        ddpm_trainer.load_model()

    # -------------------------
    # Prepare dataset for pre-trained model training.
    # -------------------------
    if not os.path.exists(pretrained_model_dataset_path):
        with torch.no_grad():
            pretrained_model_base_dataset = ddpm_trainer.model_ema.module.sampling(
                cfg.n_samples, 
                clipped_reverse_diffusion=True, device=str(device)
            ).detach().cpu().numpy()
        np.save(pretrained_model_dataset_path, pretrained_model_base_dataset)

    
    init_train_dl, init_val_dl = load_dataset(
        dataset_name=cfg.dataset_name,
        dataset_path=pretrained_model_dataset_path,
        batch_size=cfg.batch_size
    )

    init_weighted_train = get_weighted_dataset(
        dataloader=init_train_dl, device=str(device)
    )
    init_train_dl = DataLoader(init_weighted_train, batch_size=cfg.batch_size, shuffle=True)

    init_weighted_val = get_weighted_dataset(
        dataloader=init_val_dl, device=str(device)
    )
    init_val_dl = DataLoader(init_weighted_val, batch_size=cfg.batch_size, shuffle=True)

    # -------------------------
    # 2) Pre-trained model.
    # -------------------------
    task_model = instantiate(cfg.objective_model)
    mse_loss = instantiate(cfg.pretrain_loss_function)

    task_trainer = TaskModelTrainer(
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        training_epoch=cfg.epochs,
        task_model=task_model,
        loss_function=mse_loss,
        objective=cfg.objective,
        dataset_name=cfg.dataset_name,
        train_data_loader=init_train_dl,
        test_data_loader=test_dl,
        device=str(device)
    )
    
    # task_trainer.load_model(pretrained_model_path)
    if cfg.pretrain_task_model or (os.path.exists(pretrained_model_path) is False):
        task_trainer.train(
            'erm', init_train_dl, init_val_dl,
            epochs=cfg.epochs, learning_rate=cfg.learning_rate, beta=None,
            model_path=pretrained_model_path
        )

    task_trainer.load_model(pretrained_model_path)    
    test_samples, init_losses = task_trainer.test(dataloader=test_dl, test_results_path=pretrained_model_test_results_path)
    test_samples_np = test_samples.detach().cpu().numpy()
    init_losses_np = init_losses.detach().cpu().numpy()
    init_params = task_model.get_params()

    importance_sampling_loss = instantiate(cfg.importance_sampling_weight_function, task_model=task_model) 

    # -------------------------
    # 3) Sampling.
    # -------------------------
    if not os.path.exists(base_dataset_path):
        base_dataset = ddpm_trainer.model_ema.module.sampling(
                cfg.n_samples, clipped_reverse_diffusion=True, device=str(device)
            ).detach().cpu().numpy()
        np.save(base_dataset_path, base_dataset)
        
    
    if not os.path.exists(importance_dataset_path):
        # imp_samples, q_x_t_list, post_mean_t_list = ddpm_trainer.model_ema.module.importance_sampling(
        #         cfg.n_samples, loss_function=importance_sampling_loss, clipped_reverse_diffusion=True, device=str(device)
        # )
        imp_samples, q_x_t_list, post_mean_t_list = ddpm_trainer.model_ema.module.importance_sampling(
                cfg.n_samples, loss_function=importance_sampling_loss, clipped_reverse_diffusion=True, device=str(device)
        )
        
        importance_dataset = imp_samples.detach().cpu().numpy()
        np.save(importance_dataset_path, importance_dataset)

    # -------------------------
    # 4) Train task model with base or importance samples.
    # -------------------------
    orig_train_dl, orig_val_dl = load_dataset(
        dataset_name=cfg.dataset_name,
        dataset_path=base_dataset_path,
        batch_size=cfg.batch_size
    )
    imp_train_dl, imp_val_dl = load_dataset(
        dataset_name=cfg.dataset_name,
        dataset_path=importance_dataset_path,
        batch_size=cfg.batch_size
    )

    cvar_train_dl = imp_train_dl if cfg.algorithm_name == "is_cvar" else orig_train_dl
    cvar_val_dl = imp_val_dl if cfg.algorithm_name == "is_cvar" else orig_val_dl

    print("======= Computing E_q[l(x)] =======")
    E_q_lx = get_average_loss(importance_sampling_loss, dataloader=imp_train_dl, device=str(device), save_hist_path=os.path.join(output_dir, "histogram_importance_samples.jpg"))
    print("======= Computing E_p[l(x)] =======")
    E_pf_lx = get_average_loss(importance_sampling_loss, dataloader=orig_train_dl, device=str(device), save_hist_path=os.path.join(output_dir, "histogram_train_samples.jpg"))
    print("======= Computing E_train[l(x)] =======")
    E_p_lx = get_average_loss(importance_sampling_loss, dataloader=init_train_dl, device=str(device), save_hist_path=os.path.join(output_dir, "histogram_pretrain_samples.jpg"))
    
    weight_function = importance_sampling_loss if cfg.algorithm_name == "is_cvar" else None
    normalizing_constant = E_p_lx if cfg.algorithm_name == "is_cvar" else None


    cvar_weighted_train = get_weighted_dataset(
        cvar_train_dl, weight_function, normalizing_constant=normalizing_constant,
        device=str(device)
    )
    cvar_train_dl = DataLoader(ConcatDataset([cvar_weighted_train]), batch_size=cfg.batch_size, shuffle=True)

    cvar_weighted_val = get_weighted_dataset(
        cvar_val_dl, weight_function, normalizing_constant=normalizing_constant,
        device=str(device)
    )
    cvar_val_dl = DataLoader(
        ConcatDataset([cvar_weighted_val]),
        batch_size=cfg.batch_size, shuffle=True
    )
    
    task_trainer.set_alpha(E_p_lx)
    task_trainer.train(
            cfg.algorithm_name, cvar_train_dl, cvar_val_dl,
            cfg.fine_tuning_epochs, cfg.fine_tuning_learning_rate, cfg.beta,
            model_path=model_path
        )
    task_trainer.load_model(model_path)
    
    test_samples, final_losses = task_trainer.test(dataloader=test_dl, test_results_path=model_test_results_path)
    final_losses_np = final_losses.detach().cpu().numpy()


    # -------------------------
    # Visualization
    # -------------------------
    if cfg.visualization and cfg.dataset_name == "h2c":
        visualization_dir = os.path.join(output_dir, "visualization")
        from .data.datasets.heterogeneous_2d_clusters import (
            visualize_clusters_2d,
            visualize_transitions_row,
        )
        visualize_clusters_2d(
            data=test_samples_np, title="Ground Truth",
            savedir=visualization_dir, density_plot=True
        )
        visualize_clusters_2d(
            data=np.load(pretrained_model_dataset_path), savedir=visualization_dir, title=cfg.pretrain_dataset_filename, density_plot=True
        )
        visualize_clusters_2d(
            data=test_samples_np, losses=init_losses_np, title="initial model",
            savedir=visualization_dir, density_plot=False, model_params=init_params
        )
        visualize_clusters_2d(
            data=np.load(base_dataset_path), savedir=visualization_dir, title=cfg.base_dataset_filename, density_plot=True
        )
        visualize_clusters_2d(
            data=np.load(importance_dataset_path), savedir=visualization_dir, title=cfg.importance_dataset_filename, density_plot=True
        )
        visualize_clusters_2d(
            data=test_samples_np, losses=final_losses_np, savedir=visualization_dir,
            title=model_name, density_plot=False, model_params=task_model.get_params()
        )
        visualize_transitions_row(q_x_t_list,savedir=visualization_dir)
