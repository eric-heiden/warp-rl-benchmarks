"""Run a benchmark module with Warp's programmatic dependent launch enabled: python run_with_pdl.py <module> <args>."""
import runpy, sys
import warp as wp
if not hasattr(wp.config, "enable_pdl"):
    raise SystemExit("needs a Warp build with programmatic dependent launch (see ../../warp)")
wp.config.enable_pdl = True
module = sys.argv[1]
sys.argv = [module] + sys.argv[2:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
