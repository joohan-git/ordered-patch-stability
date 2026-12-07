import numpy as np
import scipy.sparse.linalg as sla

def install(ns):
    original = ns.Frame.evaluate

    def evaluate(self, x, p):
        energy, residual, tangent, data = original(self, x, p)
        if p != 0.0 or np.any(x != 0.0):
            return (energy, residual, tangent, data)
        scale = float(np.sum(self.EA * self.length))
        audit = dict(net=self.name, raw_energy=energy, raw_residual=self.residual(residual, 0.0), raw_residual_at_PD_scale=self.residual(residual, self.PD), energy_scale=scale, element_tangent_relative_difference=float(np.linalg.norm(data['ke'] - self.f.Ke) / np.linalg.norm(self.f.Ke)), global_tangent_relative_difference=float(sla.norm(tangent - self.K0) / sla.norm(self.K0)))
        assert abs(energy) <= 1e-24 * scale, audit
        assert audit['raw_residual_at_PD_scale'] <= 1e-10, audit
        assert audit['element_tangent_relative_difference'] <= 1e-10, audit
        assert audit['global_tangent_relative_difference'] <= 1e-10, audit
        ns.log('exact_zero_state_validation', **audit)
        ns.dump(f't2_zero_state_validation_{self.name}.json', audit)
        data = dict(data, en=np.zeros_like(data['en']), ef=np.zeros_like(data['ef']))
        return (0.0, np.zeros_like(residual), tangent, data)
    ns.Frame.evaluate = evaluate
