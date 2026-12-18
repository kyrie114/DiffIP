"""Master entrypoint to build and verify all 10 publication figures in llm_migration_v5/paper_figures/."""
from __future__ import annotations

import time
import plot_fig_manifold_jacobian as fm
import plot_fig0_conceptual_pipeline as f0
import plot_fig1_method_architecture as f1
import plot_fig2_principle_subspace as f2s
import plot_fig2_principle_mechanism as f2
import plot_fig3_main_lineage_eval as f3
import plot_fig4_camouflage_robustness as f4
import plot_fig5_mechanism_calibration as f5
import plot_fig6_efficiency_and_ablations as f6
import plot_fig7_cross_base_diagnosis as f7


def main():
    t0 = time.time()
    mods = (fm, f0, f1, f2s, f2, f3, f4, f5, f6, f7)
    for mod in mods:
        name = mod.__name__
        fn = [getattr(mod, a) for a in dir(mod) if a.startswith("build_fig")][0]
        fn()
        print(f"Completed {name}")
    print(f"All {len(mods)} figures built successfully in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
