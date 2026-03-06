# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

from transformers import pipeline


def text_classification(text):
    classifier = pipeline("sentiment-analysis")
    result = classifier(text)
    return result
def selective_texts():
    classifier = pipeline("zero-shot-classification")
    result = classifier("This is about studying the transformer library from hugging face", candidate_labels = ['education','Science', 'Maths'])

def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')
    hugging_face_returned = text_classification("What a day it is")
    print(hugging_face_returned)
    selective_texts()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
