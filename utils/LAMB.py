import re
import torch
from torch.optim import Optimizer

class LAMB(Optimizer):
    """Implements the LAMB optimizer (Layer-wise Adaptive Moments optimizer for Batch training).

    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining parameter groups.
        lr (float, optional): Learning rate (default: 1e-3).
        betas (Tuple[float, float], optional): Coefficients for moving averages (default: (0.9, 0.999)).
        eps (float, optional): Term to improve numerical stability (default: 1e-6).
        weight_decay (float, optional): Weight decay (L2 penalty) (default: 0).
        exclude_from_weight_decay (List[str], optional): Regex patterns to exclude parameters from weight decay.
        exclude_from_layer_adaptation (List[str], optional): Regex patterns to exclude parameters from layer adaptation.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6,
                 weight_decay=0, exclude_from_weight_decay=None,
                 exclude_from_layer_adaptation=None):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

        super().__init__(params, defaults)

        # Mapping from parameter IDs to their names
        self.param_names = {}
        for group in self.param_groups:
            group_params = group['params']
            group_names = group.get('names', [])
            for p, name in zip(group_params, group_names):
                self.param_names[id(p)] = name

        # Compile regex patterns
        self.exclude_from_weight_decay = []
        if exclude_from_weight_decay is not None:
            self.exclude_from_weight_decay = [re.compile(pattern) for pattern in exclude_from_weight_decay]

        if exclude_from_layer_adaptation is not None:
            self.exclude_from_layer_adaptation = [re.compile(pattern) for pattern in exclude_from_layer_adaptation]
        else:
            self.exclude_from_layer_adaptation = self.exclude_from_weight_decay

    def _do_use_weight_decay(self, param_name):
        if not self.exclude_from_weight_decay:
            return True
        return not any(pattern.search(param_name) for pattern in self.exclude_from_weight_decay)

    def _do_layer_adaptation(self, param_name):
        if not self.exclude_from_layer_adaptation:
            return True
        return not any(pattern.search(param_name) for pattern in self.exclude_from_layer_adaptation)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            weight_decay = group['weight_decay']
            beta1, beta2 = group['betas']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('LAMB does not support sparse gradients.')

                # Get parameter name
                param_name = self.param_names.get(id(p), '')

                state = self.state[p]

                # Initialize state if necessary
                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p.data)
                    state['v'] = torch.zeros_like(p.data)

                m, v = state['m'], state['v']
                state['step'] += 1
                current_step = state['step']

                # Update moments
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                m_hat = m / (1 - beta1 ** current_step)
                v_hat = v / (1 - beta2 ** current_step)

                # Compute update
                update = m_hat / (v_hat.sqrt() + eps)

                # Apply weight decay
                if self._do_use_weight_decay(param_name):
                    update.add_(p.data, alpha=weight_decay)

                # Layer-wise adaptation
                if self._do_layer_adaptation(param_name):
                    w_norm = torch.norm(p.data, p=2)
                    g_norm = torch.norm(update, p=2)
                    ratio = w_norm / g_norm if g_norm > 0 and w_norm > 0 else 1.0
                else:
                    ratio = 1.0

                # Update parameters
                p.data.add_(update, alpha=-lr * ratio)

        return loss