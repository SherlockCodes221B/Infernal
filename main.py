from transformers import pipeline

def audio_sample():
    pass


# Classify the texts using the sentiment analysis builtin module
def text_classification(text):
    classifier = pipeline("sentiment-analysis")
    result = classifier(text)
    return result

# This is zero shot - Basically one hot coding but with sections
def selective_texts():
    classifier = pipeline("zero-shot-classification")
    result = classifier("This is about studying the transformer library from hugging face", candidate_labels = ['education','Science', 'Maths'])
    return result

def generate_text(string):
    generator = pipeline("text-generation")
    result = generator(string)
    return result

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    hugging_face_returned = text_classification("What a day it is")
    print(hugging_face_returned)
    hugging_face_selective_texts = selective_texts()
    print(hugging_face_selective_texts)
    hugging_face_generate_text = generate_text("It is too ")
    print(hugging_face_generate_text)
