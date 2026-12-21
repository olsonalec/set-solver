## How to run this system
Files needed:
1. `set_cards.py`, which contains shared code for the two notebooks
2. `set_training.ipynb`, which trains the classifiers on top of DINOv2
3. `set_solver.ipynb`, which takes an image of the game layout and identifies the valid SETs
4. `training-photos.ipynb`, which contains 9 training photos of all the cards
5. `test-layout.png`, which is a photo of an example game
6. `set-classifiers.joblib`, which is the output of `set_training.ipynb` and contains the classifiers for identifying each card

### Training
1. Open `set_training.ipynb` in Google Colab.
2. Make sure that T4 GPU is selected for the runtime type.
3. Upload `set_cards.py` and `training-photos.zip` to the Files panel in Colab. `training-photos.zip` contains 9 photos of all the cards.
4. Run the cells in order.
5. The end result of this notebook is a classifier file `set_classifiers.joblib`, which will be used in `set_solver.ipynb`.

### Playing the Game
1. Open `set_solver.ipynb` in Google Colab.
2. Make sure that T4 GPU is selected for the runtime type.
3. Upload `set_cards.py`, `set_classifiers.joblib`, and a photo of the game (for example, `test-layout.jpg`).
4. Run the cells in order.
5. Along the way, intermediate outputs (such as the predicted labels for each card) will be shown as images
6. Step 11 finally identifies each valid SET.
7. The final two steps save all the results and allow you to download them to your computer. These results include every mask for the cards, the segmented cards, the labels for each card, and the identified SETs.

## References
1. I used MetaAI's SAM2 and DINOv2 models in this project.
2. Claude was also used for coding assistance.