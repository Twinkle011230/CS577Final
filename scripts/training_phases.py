"""Validate explicit epoch plans without loading a model or allocating a GPU."""
import math


def phase_plan(epochs, base_lr, epoch_learning_rates=None, reset_optimizer_epochs=()):
    if epochs<1:
        raise ValueError('Epoch count must be positive')
    rates=list(epoch_learning_rates) if epoch_learning_rates is not None else [base_lr]*epochs
    if len(rates)!=epochs or any(not math.isfinite(lr) or lr<=0 for lr in rates):
        raise ValueError('Provide one positive finite learning rate per epoch')
    if rates[0]!=base_lr:
        raise ValueError('The first epoch learning rate must match the base learning rate')
    resets=list(reset_optimizer_epochs)
    if len(set(resets))!=len(resets) or any(not isinstance(e,int) or isinstance(e,bool) or not 1<=e<=epochs for e in resets):
        raise ValueError('Optimizer reset epochs must be unique integers within the training plan')
    return rates,sorted(resets)


def optimizer_steps(optimizer):
    """Report actual AdamW state counters, without modifying optimizer/RNG state."""
    return sorted({int(state['step'].item()) for state in optimizer.state.values() if 'step' in state})
