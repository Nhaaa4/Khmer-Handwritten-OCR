Khmer handwritten line OCR (CRNN + CTC)

khmer-ocr-crnn-ctc.ipynb  the notebook (code + training output + results)
model/best.pt             the trained model
results/                  scores, predictions, training log and graph

Test set (217 lines): CER 5.96%, WER 20.66% (CRNN + beam search).

The class dataset is NOT included. To run the notebook, use your own copy:
upload it to Kaggle as a PRIVATE dataset, add it to the notebook,
choose GPU T4 x2, turn Internet on, then Run All.
Keep the notebook, model and dataset private until the group agrees to publish.
