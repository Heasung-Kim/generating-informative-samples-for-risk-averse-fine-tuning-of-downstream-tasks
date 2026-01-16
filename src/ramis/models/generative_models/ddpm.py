"""
References

[1] Copyright (c) 2022 Guocheng Tan https://github.com/bot66/MNISTDiffusion under MIT License
"""
import torch.nn as nn
import torch
import math
from tqdm import tqdm
CLAMP = 1.0


class DDPM(nn.Module):
    def __init__(self, data_shape, model, timesteps=1000):
        super().__init__()
        self.timesteps = timesteps
        self.data_shape = data_shape # data_shape without batch

        betas = self._cosine_variance_schedule(timesteps)

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=-1)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1. - alphas_cumprod))
        self.model = model

    def forward(self, x, noise):
        # x:NCHW
        t = torch.randint(0, self.timesteps, (x.shape[0],)).to(x.device)
        x_t = self._forward_diffusion(x, t, noise)
        pred_noise = self.model(x_t, t)

        return pred_noise

    def _chunked_ranges(self, n_samples: int, max_batch_size: int):
        """Yield (cur_batch_size,) for each chunk. """
        for start in range(0, n_samples, max_batch_size):
            end = min(n_samples, start + max_batch_size)
            yield end - start
    
    @torch.no_grad()
    def sampling(self, n_samples, clipped_reverse_diffusion=True, device="cuda", max_batch_size: int = 2000):
        """
        DDPM sampling
        """
        all_samples = []

        for cur_bs in self._chunked_ranges(n_samples, max_batch_size):
            x_t = torch.randn(
                (cur_bs,) + (self.data_shape if isinstance(self.data_shape, tuple) else (self.data_shape,))
            ).to(device)

            for i in tqdm(range(self.timesteps - 1, -1, -1), desc=f"Sampling (bs={cur_bs})", leave=False):
                noise = torch.randn_like(x_t).to(device)
                t = torch.full((cur_bs,), i, device=device, dtype=torch.long)

                if clipped_reverse_diffusion:
                    x_t, hat_x_0, pred = self._reverse_diffusion_with_clip_with_pred_mean(x_t, t, noise)
                else:
                    x_t, hat_x_0, pred = self._reverse_diffusion_with_pred_mean(x_t, t, noise)

            # chunk to cpu
            all_samples.append(x_t.detach().cpu())

        # chunk concat → (n_samples, ...)
        samples = torch.cat(all_samples, dim=0)
        return samples.to(device)
    

    def get_log_l_gradient(self, input_vector, loss_function, device):
        input_vector = input_vector.clone().detach().to(device)
        input_vector.requires_grad = True
        loss_function.zero_grad()
        pre_log_loss = loss_function(input_vector.float()) + 5e-4
        loss = torch.log(pre_log_loss).mean()
        loss.backward()
        nabla_log_l_x = input_vector.grad
        batch_size = input_vector.shape[0]
        nabla_log_l_x = nabla_log_l_x * batch_size
        return nabla_log_l_x


    def importance_sampling_dps(self, n_samples, loss_function, clipped_reverse_diffusion=True, device="cuda"):
        x_t = torch.randn(
            (n_samples,) + (self.data_shape if isinstance(self.data_shape, tuple) else (self.data_shape,))).to(device)

        posterior_mean_t_list = []
        x_t_list = []
        x_t_list.append(x_t)

        for i in tqdm(range(self.timesteps - 1, -1, -1), desc="Sampling"):
            noise = torch.randn_like(x_t).to(device)
            t = torch.tensor([i for _ in range(n_samples)]).to(device)

            latents = x_t.clone().detach().to(device)

            with torch.enable_grad():
                latents = latents.detach().requires_grad_(True)
                noise_pred = self.model(latents, t)

                alpha_t, alpha_t_cumprod, beta_t = self._coefficient(x_t, t)
                pred_original_sample = (latents - (1.0-alpha_t_cumprod).sqrt() * noise_pred) / alpha_t_cumprod.sqrt()
                reward = torch.log(loss_function(pred_original_sample))

                approx_guidance = torch.autograd.grad(outputs=reward, inputs=latents, grad_outputs=torch.ones_like(reward))[0]
            
            variance = 1.0 ** 2 * (1 -  alpha_t_cumprod/alpha_t) / (1 - alpha_t_cumprod) * (1 -alpha_t)
            std_dev_t = variance.sqrt() 
            total_coefficient = ((1.0 - alpha_t_cumprod) / alpha_t.sqrt() - (
                            1 - alpha_t_cumprod/alpha_t - std_dev_t ** 2).sqrt() * (
                                             1 - alpha_t_cumprod).sqrt()) * (1.0 / alpha_t_cumprod.sqrt())
            approx_guidance = approx_guidance * total_coefficient
            
            # Tempering Technique from Sunwoo Kim et al. ICLR 2025. https://github.com/krafton-ai/DAS
            tempering = ( (1.0 + 0.001) ** (self.timesteps - 1 - i)  - 1.0)  /  ( (1.0 + 0.001) ** (self.timesteps - 1)  - 1.0)

            # Compute the predicted next sample mean
            pred_sample_direction = (1 - alpha_t_cumprod/alpha_t - std_dev_t**2).sqrt() * noise_pred
            prev_sample_mean = (alpha_t_cumprod/alpha_t).sqrt() * pred_original_sample + pred_sample_direction

            # Add noise based on std_dev_t
            noise = torch.randn_like(latents)
            prev_sample = prev_sample_mean + std_dev_t * noise
            x_t = (prev_sample + approx_guidance * tempering)

            score = -noise_pred / (1 - alpha_t_cumprod).sqrt()
            posterior_mean_t = 1.0 / torch.sqrt(alpha_t_cumprod) * (x_t + (1.0-alpha_t_cumprod) * score )

            if clipped_reverse_diffusion:
                x_t = torch.clamp(x_t, -CLAMP, CLAMP)
            else:
                x_t = x_t

            if i % 10 == 0:
                posterior_mean_t_list.append(posterior_mean_t)
                x_t_list.append(x_t)

        return x_t, x_t_list, posterior_mean_t_list

    
    def importance_sampling(
        self,
        n_samples,
        loss_function,
        clipped_reverse_diffusion=True,
        device="cuda",
        max_batch_size: int = 3000,
    ):
        derivative_eps = 1e-8

        # 
        final_samples = []
        global_x_t_list = None
        global_posterior_mean_t_list = None

        for cur_bs in self._chunked_ranges(n_samples, max_batch_size):
            # --- 1) initial chunk 
            x_t = torch.randn(
                (cur_bs,) + (self.data_shape if isinstance(self.data_shape, tuple) else (self.data_shape,))
            ).to(device)

            # time snapshot list
            x_t_list_chunk = [x_t.detach().cpu()]   # x_t
            posterior_mean_t_list_chunk = []

            for i in tqdm(
                range(self.timesteps - 1, -1, -1),
                desc=f"IS sampling (bs={cur_bs})",
                leave=False,
            ):
                noise = torch.randn_like(x_t).to(device)
                t = torch.full((cur_bs,), i, device=device, dtype=torch.long)

                original_x_t = x_t.clone().detach().to(device)

                if clipped_reverse_diffusion:
                    x_t, pred_original_sample, pred = self._reverse_diffusion_with_clip_with_pred_mean(x_t, t, noise)
                else:
                    x_t, pred_original_sample, pred = self._reverse_diffusion_with_pred_mean(x_t, t, noise)

                alpha_t, alpha_t_cumprod, beta_t = self._coefficient(x_t, t)

                # log l(x) gradient
                dll = self.get_log_l_gradient(pred_original_sample, loss_function, device=device)

                #
                with torch.no_grad():
                    epsilon_output_x_eps_dll = self.model(original_x_t + derivative_eps * dll, t)
                    score_x_eps_dll = (0.0 - epsilon_output_x_eps_dll) / torch.sqrt(1.0 - alpha_t_cumprod)
                    score = (0.0 - pred) / torch.sqrt(1.0 - alpha_t_cumprod)

                    hessian_vector_approx = (score_x_eps_dll - score) / derivative_eps
                    total_coefficient = (1.0 - alpha_t) / torch.sqrt(alpha_t) / torch.sqrt(alpha_t_cumprod)
                    second_term = total_coefficient * (dll + (1.0 - alpha_t_cumprod) * hessian_vector_approx)
                    
                    tempering = ((1.0 + 0.001) ** (self.timesteps - 1 - i) - 1.0) / (
                        (1.0 + 0.001) ** (self.timesteps - 1) - 1.0
                    )
                    guidance = second_term * tempering
                    if clipped_reverse_diffusion:
                        guidance = torch.clamp(guidance, -CLAMP/5., CLAMP/5.)
                        
                    x_t = x_t + guidance

                    posterior_mean_t = 1.0 / torch.sqrt(alpha_t_cumprod) * (
                        original_x_t + (1.0 - alpha_t_cumprod) * score
                    )

                if i % 10 == 0:
                    posterior_mean_t_list_chunk.append(posterior_mean_t.detach().cpu())
                    x_t_list_chunk.append(x_t.detach().cpu())

            # 
            final_samples.append(x_t.detach().cpu())

            # --- 2) global list merge ---
            if global_x_t_list is None:
                # 
                global_x_t_list = x_t_list_chunk
                global_posterior_mean_t_list = posterior_mean_t_list_chunk
            else:
                # 
                for idx in range(len(global_x_t_list)):
                    global_x_t_list[idx] = torch.cat(
                        [global_x_t_list[idx], x_t_list_chunk[idx]],
                        dim=0,
                    )
                for idx in range(len(global_posterior_mean_t_list)):
                    global_posterior_mean_t_list[idx] = torch.cat(
                        [global_posterior_mean_t_list[idx], posterior_mean_t_list_chunk[idx]],
                        dim=0,
                    )

            # empty cache
            del x_t, x_t_list_chunk, posterior_mean_t_list_chunk
            torch.cuda.empty_cache()
        final_samples = torch.cat(final_samples, dim=0).to(device)

        return final_samples, global_x_t_list, global_posterior_mean_t_list


    def _cosine_variance_schedule(self, timesteps, epsilon=0.008):
        steps = torch.linspace(0, timesteps, steps=timesteps + 1, dtype=torch.float32)
        f_t = torch.cos(((steps / timesteps + epsilon) / (1.0 + epsilon)) * math.pi * 0.5) ** 2
        betas = torch.clip(1.0 - f_t[1:] / f_t[:timesteps], 0.0, 0.999)
        return betas

    def _forward_diffusion(self, x_0, t, noise):
        assert x_0.shape == noise.shape

        # Get the number of dimensions for input tensor (excluding batch dimension)
        dims = len(x_0.shape) - 1

        # Create shape tuples for reshaping based on the dimensions of x_0
        shape = [x_0.shape[0]] + [1] * dims  # Keeps batch size and sets other dimensions to 1

        return self.sqrt_alphas_cumprod.gather(-1, t).reshape(shape) * x_0 + \
            self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(shape) * noise


    @torch.no_grad()
    def _reverse_diffusion_with_pred_mean(self, x_t, t, noise):
        '''
        p(x_{t-1}|x_{t})-> mean, std

        pred_noise -> pred_mean and pred_std
        '''
        pred = self.model(x_t, t)

        # Get the number of dimensions for input tensor (excluding batch dimension)
        dims = len(x_t.shape) - 1

        # Create shape tuples for reshaping based on the dimensions of x_t
        shape = [x_t.shape[0]] + [1] * dims

        # Gather and reshape tensors to match x_t's shape
        alpha_t = self.alphas.gather(-1, t).reshape(shape)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(shape)
        beta_t = self.betas.gather(-1, t).reshape(shape)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(shape)

        # Calculate the mean value for reverse diffusion
        mean = (1. / torch.sqrt(alpha_t)) * (x_t - ((1.0 - alpha_t) / sqrt_one_minus_alpha_cumprod_t) * pred)

        # Calculate the standard deviation value for reverse diffusion
        if t.min() > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t - 1).reshape(shape)
            std = torch.sqrt(beta_t * (1. - alpha_t_cumprod_prev) / (1. - alpha_t_cumprod))
        else:
            std = 0.0
        pred_original_sample = (1. / torch.sqrt(alpha_t_cumprod)) * (x_t - sqrt_one_minus_alpha_cumprod_t * pred)

        return mean + std * noise, pred_original_sample, pred


    @torch.no_grad()
    def _coefficient(self, x_t, t):
        '''
        p(x_{t-1}|x_{t})-> mean,std

        pred_noise-> pred_mean and pred_std
        '''
        # Get the number of dimensions for input tensor (excluding batch dimension)
        dims = len(x_t.shape) - 1

        # Create shape tuples for reshaping based on the dimensions of x_t
        shape = [x_t.shape[0]] + [1] * dims

        alpha_t = self.alphas.gather(-1, t).reshape(shape)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(shape)
        beta_t = self.betas.gather(-1, t).reshape(shape)

        return alpha_t, alpha_t_cumprod, beta_t

    @torch.no_grad()
    def _reverse_diffusion_with_clip_with_pred_mean(self, x_t, t, noise):
        '''
        p(x_{0}|x_{t}), q(x_{t-1}|x_{0}, x_{t}) -> mean, std

        pred_noise -> pred_x_0 (clip to [-1.0, 1.0]) -> pred_mean and pred_std
        '''
        pred = self.model(x_t, t)

        # Get the number of dimensions for input tensor (excluding batch dimension)
        dims = len(x_t.shape) - 1

        # Create shape tuples for reshaping based on the dimensions of x_t
        shape = [x_t.shape[0]] + [1] * dims

        # Gather and reshape tensors to match x_t's shape
        alpha_t = self.alphas.gather(-1, t).reshape(shape)
        alpha_t_cumprod = self.alphas_cumprod.gather(-1, t).reshape(shape)
        beta_t = self.betas.gather(-1, t).reshape(shape)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod.gather(-1, t).reshape(shape)

        # Calculate x_0 prediction and clip to [-1, 1]
        x_0_pred = torch.sqrt(1. / alpha_t_cumprod) * x_t - torch.sqrt(1. / alpha_t_cumprod - 1.) * pred
        x_0_pred = torch.clamp(x_0_pred, -CLAMP, CLAMP)

        # Calculate mean and std based on the current and previous time step
        if t.min() > 0:
            alpha_t_cumprod_prev = self.alphas_cumprod.gather(-1, t - 1).reshape(shape)
            mean = (beta_t * torch.sqrt(alpha_t_cumprod_prev) / (1. - alpha_t_cumprod)) * x_0_pred + \
                   ((1. - alpha_t_cumprod_prev) * torch.sqrt(alpha_t) / (1. - alpha_t_cumprod)) * x_t
            std = torch.sqrt(beta_t * (1. - alpha_t_cumprod_prev) / (1. - alpha_t_cumprod))
        else:
            mean = (beta_t / (1. - alpha_t_cumprod)) * x_0_pred
            std = 0.0

        pred_original_sample = (1. / torch.sqrt(alpha_t_cumprod)) * (x_t - sqrt_one_minus_alpha_cumprod_t * pred)

        return mean + std * noise, pred_original_sample, pred

    
    def _build_subschedule(self, n_steps: int, device):
        """
        
        """
        T = self.timesteps  # e.g., 1000
        taus = torch.linspace(0, T - 1, steps=n_steps, dtype=torch.long, device=device)

        # cumulative alpha
        alpha_bar_full = self.alphas_cumprod[taus]  # (n_steps,)
        
        alpha_bar_prev = torch.cat(
            [torch.ones(1, device=device, dtype=alpha_bar_full.dtype),
             alpha_bar_full[:-1]],
            dim=0,
        )

        alphas_sub = alpha_bar_full / alpha_bar_prev  # (n_steps,)
        betas_sub = 1.0 - alphas_sub                  # (n_steps,)

        return taus, alphas_sub, alpha_bar_full, betas_sub


    @torch.no_grad()
    def sampling_ddpm_T(
        self,
        n_samples: int,
        clipped_reverse_diffusion: bool = True,
        device: str = "cuda",
        max_batch_size: int = 2000,
        n_steps: int = 100,
    ):
        """
        T-steps sampling
        """
        all_samples = []

        for cur_bs in self._chunked_ranges(n_samples, max_batch_size):
            x_t = torch.randn(
                (cur_bs,)
                + (self.data_shape if isinstance(self.data_shape, tuple) else (self.data_shape,))
            ).to(device)

            taus, alphas_sub, alpha_bar_sub, betas_sub = self._build_subschedule(
                n_steps=n_steps, device=device
            )

            for k in tqdm(
                range(n_steps - 1, -1, -1),
                desc=f"DDPM-100 sampling (bs={cur_bs})",
                leave=False,
            ):
                t_full = taus[k]
                t_batch = torch.full(
                    (cur_bs,), t_full, device=device, dtype=torch.long
                )

                eps = self.model(x_t, t_batch)

                alpha_k = alphas_sub[k]
                alpha_bar_k = alpha_bar_sub[k]
                beta_k = betas_sub[k]

                if k > 0:
                    alpha_bar_prev_k = alpha_bar_sub[k - 1]
                else:
                    alpha_bar_prev_k = torch.tensor(
                        1.0, device=device, dtype=alpha_bar_k.dtype
                    )

                dims = len(x_t.shape) - 1
                shape = [1] + [1] * dims

                alpha_k = alpha_k.view(*shape)
                alpha_bar_k = alpha_bar_k.view(*shape)
                alpha_bar_prev_k = alpha_bar_prev_k.view(*shape)
                beta_k = beta_k.view(*shape)

                sqrt_one_minus_alpha_bar_k = torch.sqrt(1.0 - alpha_bar_k)

                x0_pred = (x_t - sqrt_one_minus_alpha_bar_k * eps) / torch.sqrt(alpha_bar_k)

                if clipped_reverse_diffusion:
                    x0_pred = torch.clamp(x0_pred, -CLAMP, CLAMP)

                if k > 0:
                    mean = (
                        beta_k * torch.sqrt(alpha_bar_prev_k) / (1.0 - alpha_bar_k) * x0_pred
                        + (1.0 - alpha_bar_prev_k)
                        * torch.sqrt(alpha_k)
                        / (1.0 - alpha_bar_k)
                        * x_t
                    )
                    var = beta_k * (1.0 - alpha_bar_prev_k) / (1.0 - alpha_bar_k)
                    std = torch.sqrt(var)
                else:
                    mean = (
                        beta_k / (1.0 - alpha_bar_k) * x0_pred
                        if clipped_reverse_diffusion
                        else x0_pred
                    )
                    std = 0.0

                noise = torch.randn_like(x_t)
                x_t = mean + std * noise

            all_samples.append(x_t.detach().cpu())

        samples = torch.cat(all_samples, dim=0)
        return samples.to(device)
    
    def importance_sampling_T(
        self,
        n_samples,
        loss_function,
        clipped_reverse_diffusion: bool = True,
        device: str = "cuda",
        max_batch_size: int = 200,
        n_steps: int = 100,
    ):
        """
        T-step sampling
        """
        derivative_eps = 1e-1

        final_samples = []
        global_x_t_list = None
        global_posterior_mean_t_list = None

        for cur_bs in self._chunked_ranges(n_samples, max_batch_size):
            x_t = torch.randn(
                (cur_bs,)
                + (self.data_shape if isinstance(self.data_shape, tuple) else (self.data_shape,))
            ).to(device)

            taus, alphas_sub, alpha_bar_sub, betas_sub = self._build_subschedule(
                n_steps=n_steps, device=device
            )

            x_t_list_chunk = [x_t.detach().cpu()]
            posterior_mean_t_list_chunk = []

            for k in tqdm(
                range(n_steps - 1, -1, -1),
                desc=f"ISSGM-100 sampling (bs={cur_bs})",
                leave=False,
            ):
                # Current coarse step corresponds to original time index
                t_full = taus[k]
                t_batch = torch.full(
                    (cur_bs,), t_full, device=device, dtype=torch.long
                )

                noise = torch.randn_like(x_t).to(device)
                original_x_t = x_t.clone().detach()

                # ---------- (1) base DDPM 1-step (coarse) ----------
                pred = self.model(x_t, t_batch)

                # Scalar coefficients
                alpha_k = alphas_sub[k]
                alpha_bar_k = alpha_bar_sub[k]
                beta_k = betas_sub[k]

                if k > 0:
                    alpha_bar_prev_k = alpha_bar_sub[k - 1]
                else:
                    alpha_bar_prev_k = torch.tensor(
                        1.0, device=device, dtype=alpha_bar_k.dtype
                    )

                dims = len(x_t.shape) - 1
                shape = [1] + [1] * dims

                alpha_k_t = alpha_k.view(*shape)
                alpha_bar_k_t = alpha_bar_k.view(*shape)
                alpha_bar_prev_k_t = alpha_bar_prev_k.view(*shape)
                beta_k_t = beta_k.view(*shape)

                sqrt_one_minus_alpha_bar_k = torch.sqrt(1.0 - alpha_bar_k_t)

                # x0_hat used in Tweedie
                pred_original_sample = (
                    x_t - sqrt_one_minus_alpha_bar_k * pred
                ) / torch.sqrt(alpha_bar_k_t)

                if clipped_reverse_diffusion:
                    pred_original_sample = torch.clamp(pred_original_sample, -1.0, 1.0)

                # DDPM posterior mean / var (based on coarse index k)
                if k > 0:
                    mean = (
                        beta_k_t
                        * torch.sqrt(alpha_bar_prev_k_t)
                        / (1.0 - alpha_bar_k_t)
                        * pred_original_sample
                        + (1.0 - alpha_bar_prev_k_t)
                        * torch.sqrt(alpha_k_t)
                        / (1.0 - alpha_bar_k_t)
                        * x_t
                    )
                    var = beta_k_t * (1.0 - alpha_bar_prev_k_t) / (1.0 - alpha_bar_k_t)
                    std = torch.sqrt(var)
                else:
                    mean = (
                        beta_k_t / (1.0 - alpha_bar_k_t) * pred_original_sample
                        if clipped_reverse_diffusion
                        else pred_original_sample
                    )
                    std = 0.0

                x_t = mean + std * noise

                # ---------- (2) guidance term ----------
                # Gradient of log importance 
                dll = self.get_log_l_gradient(
                    pred_original_sample, loss_function, device=device
                )

                with torch.no_grad():
                    # score
                    score = -pred / torch.sqrt(1.0 - alpha_bar_k_t)

                    # Hessian-vector product approximation
                    eps_out = self.model(original_x_t + derivative_eps * dll, t_batch)
                    score_x_eps_dll = -eps_out / torch.sqrt(1.0 - alpha_bar_k_t)
                    hessian_vector_approx = (
                        score_x_eps_dll - score
                    ) / derivative_eps

                    # total_coefficient 
                    total_coefficient = (1.0 - alpha_k_t) / (
                        torch.sqrt(alpha_k_t) * torch.sqrt(alpha_bar_k_t)
                    )

                    second_term = total_coefficient * (
                        dll + (1.0 - alpha_bar_k_t) * hessian_vector_approx
                    )

                    # Tempering 
                    tempering = (
                        (1.0 + 0.001) ** (n_steps - 1 - k) - 1.0
                    ) / ((1.0 + 0.001) ** (n_steps - 1) - 1.0)
                    print(f"step: {k}, tempering: {tempering}, second_term norm: {second_term.norm().item()}, x_t norm: {x_t.norm().item()}")
                    
                    x_t = x_t + second_term * tempering

                    # posterior_mean_t: E[X0 | X_t] as viewed from Tweedie
                    posterior_mean_t = (original_x_t + (1.0 - alpha_bar_k_t) * score) / torch.sqrt(
                        alpha_bar_k_t
                    )

                    if clipped_reverse_diffusion:
                        x_t = torch.clamp(x_t, -1.0, 1.0)

                if k % 10 == 0:
                    posterior_mean_t_list_chunk.append(posterior_mean_t.detach().cpu())
                    x_t_list_chunk.append(x_t.detach().cpu())

            final_samples.append(x_t.detach().cpu())

            if global_x_t_list is None:
                global_x_t_list = x_t_list_chunk
                global_posterior_mean_t_list = posterior_mean_t_list_chunk
            else:
                for idx in range(len(global_x_t_list)):
                    global_x_t_list[idx] = torch.cat(
                        [global_x_t_list[idx], x_t_list_chunk[idx]], dim=0
                    )
                for idx in range(len(global_posterior_mean_t_list)):
                    global_posterior_mean_t_list[idx] = torch.cat(
                        [
                            global_posterior_mean_t_list[idx],
                            posterior_mean_t_list_chunk[idx],
                        ],
                        dim=0,
                    )

            del x_t, x_t_list_chunk, posterior_mean_t_list_chunk
            torch.cuda.empty_cache()

        final_samples = torch.cat(final_samples, dim=0).to(device)
        return final_samples, global_x_t_list, global_posterior_mean_t_list
