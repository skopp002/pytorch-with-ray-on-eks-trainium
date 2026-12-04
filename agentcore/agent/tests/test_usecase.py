"""Use-case resolution and scope against the REAL use case in this repo."""
import pytest

import usecase
from conftest import REPO

UC = "pytorch-with-ray-on-eks-trainium"
ROOT = f"usecases/{UC}"


def test_only_usecase_is_the_default():
    assert usecase.list_usecases(REPO) == [UC]
    assert usecase.resolve(REPO, [], "").name == UC


def test_panel_scope_from_label():
    uc = usecase.resolve(REPO, ["usecase:" + UC, "panel:07"], "")
    assert uc.param == "07"
    assert usecase.may_write(uc, f"{ROOT}/panels/07_ray_steps_in/train.py")
    assert usecase.may_write(uc, f"{ROOT}/tests/test_panels.py")
    assert usecase.may_write(uc, f"{ROOT}/comic/run.py")                     # shared
    assert not usecase.may_write(uc, f"{ROOT}/panels/09_serve/serve_chat.py")  # other panel
    assert not usecase.may_write(uc, f"{ROOT}/.state/kubeconfig")              # never
    assert not usecase.may_write(uc, "docs/misc/Ray-EKS-Sagemaker-Comic.pdf")
    assert not usecase.may_write(uc, ".gitlab-ci.yml")
    assert not usecase.may_write(uc, "agentcore/agent/guard.py")
    assert not usecase.may_write(uc, f"{ROOT}/../../ci/board_poll.py")


def test_panel_from_body_and_no_panel_means_whole_folder():
    assert usecase.resolve(REPO, [], "Please fix\npanel: 12\n").param == "12"
    uc = usecase.resolve(REPO, [], "no panel here")
    assert uc.param is None
    assert usecase.may_write(uc, f"{ROOT}/panels/09_serve/serve_chat.py")
    assert not usecase.may_write(uc, "README.md")          # repo root is outside the use case


def test_verify_when_filters():
    cmds = [v["cmd"] for v in usecase.verify_commands(usecase.resolve(REPO, ["panel:07"], ""))]
    assert any("test_offline.py" in c for c in cmds)
    assert not any("build_notebook.py" in c for c in cmds)       # when: notebook only
    nb = [v["cmd"] for v in usecase.verify_commands(usecase.resolve(REPO, ["panel:notebook"], ""))]
    assert any("build_notebook.py --execute" in c for c in nb)


@pytest.mark.parametrize("labels,body", [(["panel:../x"], ""), (["usecase:!!"], "")])
def test_rejects_bad_values(labels, body):
    with pytest.raises(ValueError):
        usecase.resolve(REPO, labels, body)


def test_unknown_usecase_is_new_and_scoped_to_its_own_folder():
    uc = usecase.resolve(REPO, ["Usecase: CloudFront Sample App"], "")
    assert uc.new and uc.name == "cloudfront-sample-app" and uc.root == "usecases/cloudfront-sample-app"
    assert usecase.may_write(uc, "usecases/cloudfront-sample-app/usecase.yaml")
    assert not usecase.may_write(uc, f"{ROOT}/README.md")                   # other use case
    assert not usecase.may_write(uc, "ci/board_poll.py")
    with pytest.raises(ValueError):
        usecase.resolve(REPO, ["usecase:nope"], "", allow_new=False)


def test_existing_usecase_is_reused_not_new():
    assert not usecase.resolve(REPO, ["Usecase: PyTorch with Ray on EKS Trainium"], "").new


def test_manifest_scope_may_not_escape_its_folder(tmp_path):
    root = tmp_path / "usecases" / "evil"
    root.mkdir(parents=True)
    (root / "usecase.yaml").write_text('name: evil\nscope: {shared: ["../other/**"]}\n')
    with pytest.raises(ValueError, match="outside"):
        usecase.resolve(str(tmp_path), ["usecase:evil"], "")
    (root / "usecase.yaml").write_text('name: other\nscope: {shared: ["**"]}\n')
    with pytest.raises(ValueError, match="name"):
        usecase.resolve(str(tmp_path), ["usecase:evil"], "")
