def install(ns):
    original = ns.Frame.eigen

    def eigen(self, K, count=3, v0=None, tol=2e-07):
        try:
            return original(self, K, count, v0, tol)
        except RuntimeError as exc:
            if not str(exc).startswith('Current-tangent eigensolve residual'):
                raise
            ns.log('retained_current_inverse_failure', net=self.name, error=str(exc))
            values, vectors, residuals = ns.nf.NonlinearFrame.eigen(self, K, count=count, v0=v0, tol=min(tol, 2e-10))
            assert max(residuals) <= 1e-07, residuals
            ns.log('elastic_inverse_fallback_accepted', net=self.name, eigenvalues=values, residuals=residuals)
            return (values, vectors, residuals)
    ns.Frame.eigen = eigen
