# Quick deployment checklist

## A. Put the files on GitHub

- [ ] Create a new repository named `foundation-fem-analysis`.
- [ ] Choose Public if you want your teacher to inspect it without repository access permissions.
- [ ] Upload the contents of this folder (not the ZIP file itself).
- [ ] Verify `streamlit_app.py` and `requirements.txt` are in the repository root.

## B. Publish the interactive app

- [ ] Open https://share.streamlit.io/ and sign in with GitHub.
- [ ] Click Create app / Deploy an app.
- [ ] Select the repository and `main` branch.
- [ ] Set Main file path to `streamlit_app.py`.
- [ ] Open Advanced settings and select Python 3.12.
- [ ] Click Deploy.
- [ ] Wait for the build to complete and open the generated `.streamlit.app` URL.

## C. Share with your teacher

Send the generated Streamlit URL to run the model in a browser. Optionally send the GitHub repository URL to allow review of the Python source and README.

Note: GitHub Pages alone cannot execute this Python/OpenSeesPy model. The interactive browser app runs on Streamlit Community Cloud; GitHub stores the project source and dependency list.
