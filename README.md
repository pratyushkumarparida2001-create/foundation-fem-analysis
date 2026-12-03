# Foundation FEM Analysis App

A browser-based Streamlit application for preliminary academic analysis of shallow and pile foundations using the supplied four-layer soil profile.

## Open the live model

After deployment on Streamlit Community Cloud, share the generated `https://<your-app-name>.streamlit.app` URL with your teacher. The GitHub repository page displays the source files; the Streamlit URL opens the interactive calculation application in a browser.

## Included analyses

### Shallow foundation
- 2D plane-strain OpenSeesPy soil-continuum model.
- Four-layer soil profile with editable layer properties and groundwater-table depth.
- Applied footing load, width, embedment, bearing-capacity and settlement checks.
- Settlement and vertical-stress contour plots, load-settlement tables, and Excel export.

### Pile foundation
- Axial finite-element pile model using pile bar elements.
- Nonlinear shaft `t-z` springs and toe `Q-z` spring.
- Square pile section with area `B²` and perimeter `4B`.
- Load-settlement response, pile axial force, movement profile, shaft mobilisation, capacity summary, and Excel export.
- Default pile inputs: `B = 1.0 m`, `L = 30 m`, and total pile-head load `P = 2,000 kN`.

## Deploy this app from GitHub

1. Extract the downloaded ZIP file.
2. Sign in to [GitHub](https://github.com/) and create a **New repository**. A suggested repository name is `foundation-fem-analysis`.
3. For easiest teacher access, set the repository to **Public**. Do not add passwords, tokens, or private data.
4. Upload all files and folders from this project into the repository's top level. Confirm that `streamlit_app.py` and `requirements.txt` are visible in the repository root.
5. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
6. Choose **Create app** / **Deploy an app**, then select your repository, branch `main`, and main file path `streamlit_app.py`.
7. In **Advanced settings**, select **Python 3.12**. OpenSeesPy 3.8.0.0 requires this runtime for its current platform binaries.
8. Deploy the app. Once it finishes, Streamlit provides a web URL ending in `.streamlit.app`.
9. Send that `.streamlit.app` URL to your teacher. You may also send the GitHub repository URL so the teacher can inspect the source code.

Official deployment instructions: [Streamlit Community Cloud — Deploy your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Run locally (Python 3.12)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Important model notes

- The shallow-foundation model is a 2D plane-strain, 1 m-thick strip idealisation; it is not a full 3D square-footing analysis.
- The pile model is a 1D axial load-transfer finite-element model with nonlinear shaft and toe transfer springs; it is not a 2D/3D soil-continuum model.
- The pile transfer curves and shaft/toe resistance coefficients are preliminary assumptions and must be checked against the relevant design standard, local ground investigation, and static pile load testing where required.
- Do not treat a passing numerical result as proof of field performance or code compliance. Independently verify inputs, assumptions, and design results before engineering use.
- The model is provided for academic demonstration and preliminary study.

## Dependencies

See `requirements.txt`. The project is configured for Python 3.12 and OpenSeesPy 3.8.0.0.
