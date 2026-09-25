"""One isolated formula control using the established matched-resume trainer."""
import json
from pathlib import Path
import sys
import torch
from qwen25vl import loss_gold_exempt as variant


def self_test():
    """CPU value/gradient tests, with no model load or persistent side effects."""
    x = torch.tensor([[[0., 3., 1., -1.], [0., 2., 4., -1.],
                       [0., 2., 1., -1.]]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[1, 2, -100]])
    markers = (1, 3)
    before = x.detach().clone()
    old = x.logsumexp(-1) - x[:, :, [0, 2]].logsumexp(-1)
    new = variant.gold_exempt_token_ul(x, labels, markers)
    assert torch.equal(new[:, 1:], old[:, 1:])
    assert 0 <= new[0, 0] < old[0, 0]
    oldgrad = torch.autograd.grad(old.sum(), x, retain_graph=True)[0]
    newgrad = torch.autograd.grad(new.sum(), x, retain_graph=True)[0]
    assert oldgrad[0, 0, 1] > 0 and newgrad[0, 0, 1] < 0
    assert newgrad[0, 0, 3] > 0
    assert torch.equal(oldgrad[:, 1:], newgrad[:, 1:])
    assert torch.autograd.gradcheck(lambda z: variant.gold_exempt_token_ul(z, labels, markers), (x,))
    assert torch.equal(x.detach(), before)
    extreme = torch.tensor([[[1000., -1000., 0., 100.]]], requires_grad=True)
    loss = variant.gold_exempt_token_ul(extreme, torch.tensor([[1]]), markers).sum()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(extreme.grad).all()
    print(json.dumps({"cpu_self_test": "passed", "gradient_check": "passed"}), flush=True)


def main():
    """Run unchanged trainer with a private loss function; record the intervention."""
    self_test()
    if sys.argv[1:] == ["--self-test"]:
        return
    from qwen25vl import resume as trainer
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        trainer.main()
        return
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    output.mkdir(parents=True, exist_ok=False)
    recipe = {
        "intervention": "gold_exempt_token_ul_v1",
        "changed_terms": ["token_suppression", "clean_payload_suppression"],
        "single_formula_change": "exclude current gold token from forbidden payload token set",
        "unchanged": "onset, sequence, margin, CE, weights, no KL, sampler, resume, optimizer, evaluation",
        "source_checkpoint": sys.argv[sys.argv.index("--resume") + 1],
        "matched_control": "20260920_sequence_hard_eos_seed44_resume4096_lr2e6_v1",
        "historical_rng_complete": False,
        "test_used_for_design": False,
        "argv": sys.argv[1:],
    }
    (output / "loss_variant.json").write_text(json.dumps(recipe, indent=2) + "\n")
    original = trainer.compute_genlock_losses
    first = True

    def isolated_loss(**kwargs):
        """Use variant; first real batch verifies all other terms unchanged."""
        nonlocal first
        result = variant.compute_genlock_losses(**kwargs)
        if first:
            with torch.no_grad():
                reference = original(**kwargs)
            changed = {"token_suppression", "clean_payload_suppression"}
            for name in result.terms:
                if name not in changed:
                    torch.testing.assert_close(result.terms[name], reference.terms[name], rtol=0, atol=0)
            for name in changed:
                assert result.terms[name].detach() <= reference.terms[name] + 1e-5
            receipt = {"non_intervention_terms_identical": True,
                       "old": {k: float(reference.terms[k]) for k in changed},
                       "new": {k: float(result.terms[k].detach()) for k in changed}}
            (output / "first_batch_formula_check.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps(receipt), flush=True)
            first = False
        return result

    trainer.compute_genlock_losses = isolated_loss
    trainer.main()


if __name__ == "__main__":
    main()
