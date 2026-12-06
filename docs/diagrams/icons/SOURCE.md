# Icon provenance

| File | Source | Original file |
|---|---|---|
| `bedrock.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Artificial-Intelligence/64/Arch_Amazon-Bedrock_64@5x.png` |
| `s3.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Storage/64/Arch_Amazon-Simple-Storage-Service_64@5x.png` |
| `iam.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Security-Identity/64/Arch_AWS-Identity-and-Access-Management_64@5x.png` |
| `agentcore.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Artificial-Intelligence/64/Arch_Amazon-Bedrock-AgentCore_64@5x.png` |
| `ecr.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Containers/64/Arch_Amazon-Elastic-Container-Registry_64@5x.png` |
| `codebuild.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Developer-Tools/64/Arch_AWS-CodeBuild_64@5x.png` |
| `cloudwatch.png` | AWS Architecture Icons package (04/30/2026) | `Arch_Management-Tools/64/Arch_Amazon-CloudWatch_64@5x.png` |
| `claude-code.png` | supplied by the repo owner (Claude Code wordmark, 2026-12-04) | padded onto a square of its own background colour so it doesn't stretch; used on the two Claude Code tiles |
| `claude.svg`, `gitlab.svg`, `github.svg` | [simple-icons](https://simpleicons.org) 16.39.0 (CC0-1.0), `icons/<name>.svg` | the brands' own logomarks, one colour; tinted in the diagrams (Claude #e08a6b, GitLab orange, GitHub white). Downloaded by the repo owner with `npm pack simple-icons` |
| `claude-code-wordmark.png` | the owner-supplied Claude Code wordmark, trimmed to the text | used on the three.js cards |
| `ergo.png`, `ergo-wordmark.png` | supplied by the repo owner ("Amazon Ergo" wordmark, screenshot 2026-12-04) | trimmed to the text (`ergo-wordmark.png`), then padded onto a square of its own background (`ergo.png`) |
| `github.png` | GitHub's Octocat mark, from [gilbarbara/logos](https://github.com/gilbarbara/logos) `logos/github-icon.svg` | copied from this owner's ripple-slack-agentcore project, which records the same source |

Extraction: `unzip -o -q -j Icon-package_04302026.*.zip '<path above>' -d /tmp/awsicons`, then copy here.
No look-alike icons: a tile with no official mark shows a letter instead.

## three.js

`solution-usage.html` and `solution-architecture.html` (through `diagram.js`) load three.js 0.187.0 (MIT) from `docs/diagrams/vendor/three/`, which is **not committed**
(`.gitignore`). To view or re-render the diagram, recreate it once:

```bash
cd /tmp && npm pack three@0.187.0 && tar xzf three-0.187.0.tgz
V=<repo>/docs/diagrams/vendor/three; mkdir -p "$V/addons"
cp package/build/three.module.js package/build/three.core.js package/LICENSE "$V/"
cp package/examples/jsm/renderers/CSS2DRenderer.js package/examples/jsm/geometries/RoundedBoxGeometry.js "$V/addons/"
```

`solution-usage.png` and `solution-architecture.png` are committed, so the diagrams can be seen without three.js.
DeepSeek has no mark here: its tile shows the letter D.
