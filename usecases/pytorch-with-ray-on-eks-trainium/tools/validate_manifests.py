"""Validate every YAML manifest under panels/ against its real schema.

  * ray.io/v1 (RayCluster / RayJob / RayService) -> KubeRay CRD openAPIV3Schema
  * monitoring.coreos.com/v1 (PodMonitor)        -> prometheus-operator CRD schema
  * core Kubernetes kinds (Pod, PVC, ...)        -> `kubectl apply --dry-run=server`
                                                    (nothing is created); skipped
                                                    if no cluster is reachable
  * eksctl / kubeadm configs                     -> YAML parse here; eksctl
                                                    dry-run lives in panel 5

CRD schemas are made strict (unknown fields rejected) so typos fail loudly
instead of being silently pruned by the API server.

    python tools/validate_manifests.py
"""

import glob
import os
import subprocess
import sys
import urllib.request

import jsonschema
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PANELS = os.path.join(ROOT, "panels")
CACHE = os.environ.get("CRD_CACHE", os.path.join(os.environ.get("COMIC_STATE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".state")), "crds"))
KUBERAY = os.environ.get("KUBERAY_VERSION", "v1.4.0")
PROM_OP = os.environ.get("PROM_OPERATOR_VERSION", "v0.85.0")
CRDS = {
    ("ray.io/v1", "RayCluster"): f"https://raw.githubusercontent.com/ray-project/kuberay/{KUBERAY}/helm-chart/kuberay-operator/crds/ray.io_rayclusters.yaml",
    ("ray.io/v1", "RayJob"): f"https://raw.githubusercontent.com/ray-project/kuberay/{KUBERAY}/helm-chart/kuberay-operator/crds/ray.io_rayjobs.yaml",
    ("ray.io/v1", "RayService"): f"https://raw.githubusercontent.com/ray-project/kuberay/{KUBERAY}/helm-chart/kuberay-operator/crds/ray.io_rayservices.yaml",
    ("monitoring.coreos.com/v1", "PodMonitor"): f"https://raw.githubusercontent.com/prometheus-operator/prometheus-operator/{PROM_OP}/example/prometheus-operator-crd/monitoring.coreos.com_podmonitors.yaml",
}
CONFIG_ONLY = {"eksctl.io/v1alpha5", "kubeadm.k8s.io/v1beta4"}


def strict(schema):
    """Reject unknown fields wherever the CRD lists properties explicitly."""
    if isinstance(schema, dict):
        if ("properties" in schema and "additionalProperties" not in schema
                and not schema.get("x-kubernetes-preserve-unknown-fields")):
            schema["additionalProperties"] = False
        for v in schema.values():
            strict(v)
    elif isinstance(schema, list):
        for v in schema:
            strict(v)
    return schema


def crd_schema(api, kind):
    url = CRDS[(api, kind)]
    path = os.path.join(CACHE, os.path.basename(url))
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    crd = yaml.safe_load(open(path))
    version = api.split("/")[1]
    v = next(v for v in crd["spec"]["versions"] if v["name"] == version)
    s = strict(v["schema"]["openAPIV3Schema"])
    s["properties"]["metadata"] = {"type": "object"}  # ObjectMeta is validated by the API server
    return s


def cluster_reachable():
    """Server dry-run only against a cluster you chose explicitly -- never the ambient ~/.kube/config.

    Allowed: the laptop stack's private kubeconfig (COMIC_LAPTOP=1, i.e. opt-in KWOK), or
    --kubeconfig PATH on the command line (e.g. the real-AWS notebook's .state/real/kubeconfig).
    """
    if "--kubeconfig" in sys.argv:
        os.environ["KUBECONFIG"] = sys.argv[sys.argv.index("--kubeconfig") + 1]
    elif os.environ.get("COMIC_LAPTOP") != "1":
        print("  (no server dry-run: run under the laptop env or pass --kubeconfig PATH)")
        return False
    return subprocess.run(["kubectl", "get", "--raw=/readyz", "--request-timeout=10s"],
                          capture_output=True).returncode == 0


def main():
    files = sorted(glob.glob(os.path.join(PANELS, "*", "*.yaml")))
    online = cluster_reachable()
    failures = 0
    for f in files:
        rel = os.path.relpath(f, PANELS)
        for doc in yaml.safe_load_all(open(f)):
            if not doc:
                continue
            api, kind = doc.get("apiVersion"), doc.get("kind")
            try:
                if (api, kind) in CRDS:
                    jsonschema.validate(doc, crd_schema(api, kind))
                    how = f"CRD schema ({KUBERAY if api == 'ray.io/v1' else PROM_OP})"
                    if kind == "RayService":  # serveConfigV2 is a YAML string: parse it too
                        yaml.safe_load(doc["spec"]["serveConfigV2"])["applications"][0]["import_path"]
                    if kind == "RayJob" and "runtimeEnvYAML" in doc["spec"]:
                        yaml.safe_load(doc["spec"]["runtimeEnvYAML"])
                elif api in CONFIG_ONLY:
                    how = "YAML parse (tool config)"
                elif online:
                    r = subprocess.run(["kubectl", "apply", "--dry-run=server", "-f", "-",
                                        "--request-timeout=30s"],
                                       input=yaml.safe_dump(doc), capture_output=True, text=True)
                    if r.returncode:
                        raise ValueError(r.stderr.strip())
                    how = "kubectl --dry-run=server"
                else:
                    how = "SKIPPED (no cluster for server dry-run)"
                print(f"  OK    {rel:52s} {kind:22s} {how}")
            except Exception as e:  # noqa: BLE001
                failures += 1
                msg = getattr(e, "message", str(e)).splitlines()[0]
                path = "/".join(map(str, getattr(e, "absolute_path", [])))
                print(f"  FAIL  {rel:52s} {kind:22s} {path} {msg}")
    print("SUCCESS" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
