# [Multi-Class-Classification-News-Anchors](https://github.com/QuinnJL04/Multi-Class-Classification-News-Anchors)
- Paolo Lanaro, Vijay Chinnam, Quinn Louie

Classify the political leaning of articles


### Clone the repo with the following command so that the Qbias repo also gets pulled;
- `git clone --recurse-submodules https://github.com/QuinnJL04/Multi-Class-Classification-News-Anchors`

### If you cloned the repo without having run the above command, use this:
- `git submodule update --init`

## Installation & Operation
- Run `pip install -r requirements.txt` in the root of this project to install all necessary dependencies


### Transformer
- Make sure you've downloaded the spacy `en_core_web_sm` package. E.g. run `spacy download en_core_web_sm`
- Change directory to `src`. Stay in `src` directory for next couple commands:
    - Run `python preprocess.py` to generate the necessary data splits
    - Run `python transformer.py --mode train` to train the transformer model on the data. This'll also generate training curve plots at `src/training_curves.png`
    - Run `python transformer.py --mode eval` to evaluate the models performance and get a description of the evaluation
    - Run `python transformer.py --mode predict --text "Article text here"` to predict the class for your text (AKA see the model in action)
