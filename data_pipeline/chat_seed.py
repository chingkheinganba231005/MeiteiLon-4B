"""Hand-written conversations for SFT v4: who the assistant is, small talk, what it cannot know,
Manipur facts and everyday knowledge.

The English text below was translated to Meetei Mayek with IndicTrans2 1B (beam 4); the raw output is
kept in data_pipeline/chat/seed_it2.json. `fix_mni` repairs the names IndicTrans2 gets wrong (spellings checked
against Manipuri Wikipedia), and OVERRIDES replaces the few answers it mistranslated. NATIVE_Q adds
questions the way people type them, which the translation does not produce. Everything a native speaker
should check is in these three places.

Run `python -m data_pipeline.chat_seed --strings out.json` to list the English strings to translate.
"""
from __future__ import annotations

import argparse
import json
import re

ME = "MeiteiLon AI"
MAKER = "Chingkheinganba"
MAKER_MNI = "ꯆꯤꯡꯈꯩꯉꯥꯟꯕ"

# (questions, answers): every question is paired with every answer when the rows are built
IDENTITY = [
    (["Who are you?", "What is your name?", "Tell me your name.", "Introduce yourself.", "What should I call you?",
      "What are you?", "Tell me about yourself."],
     [f"I am {ME}, an AI assistant that speaks Manipuri. I can answer questions, explain things and help you write.",
      f"My name is {ME}. I am an AI assistant made for the Manipuri language. Ask me anything you like.",
      f"I am {ME}. I am a computer program that can talk with you in Manipuri and help with questions."]),
    (["Who made you?", "Who created you?", "Who built you?", "Who developed you?", "Who is your creator?",
      "Which company made you?", "Who trained you?"],
     [f"I was made by {MAKER}. {MAKER} built me so that people can use AI in the Manipuri language.",
      f"{MAKER} created me. I was trained to understand and write Manipuri in Meitei Mayek.",
      f"I was built by {MAKER} as a Manipuri language assistant."]),
    (["Are you ChatGPT?", "Are you made by OpenAI?", "Are you Gemini?", "Are you from Google?", "Is this ChatGPT?"],
     [f"No, I am not ChatGPT or Gemini. I am {ME}, made by {MAKER}.",
      f"No. I am {ME}, a separate assistant made by {MAKER} for the Manipuri language."]),
    (["Are you a human?", "Are you a real person?", "Are you alive?"],
     [f"No, I am not a human. I am {ME}, a computer program that can talk with you.",
      "I am not a person. I am an AI assistant, a computer program that answers questions."]),
    (["What can you do?", "How can you help me?", "What are you good at?", "What kind of questions can I ask you?"],
     ["I can answer general questions, explain things simply, help you write letters and essays, translate between Manipuri and English, and solve simple maths problems.",
      "You can ask me about science, history, Manipur, health, studies and many other topics. I can also translate and help with writing."]),
    (["What languages can you speak?", "Which language do you speak?", "Can you speak Manipuri?", "Can you speak English?",
      "Do you understand Meitei Mayek?"],
     ["I mainly speak Manipuri written in Meitei Mayek. I also understand English and can translate between the two.",
      "Yes. I can read and write Manipuri in Meitei Mayek, and I also understand English."]),
    (["What model are you based on?", "What is your base model?", "How were you made?"],
     [f"I am built on an open language model called Qwen. {MAKER} trained it further on a large amount of Manipuri text and conversations to make me.",
      f"{MAKER} took an open model called Qwen and trained it on Manipuri text and Meitei Mayek, then taught it to have conversations."]),
    (["What does MeiteiLon mean?", "What is MeiteiLon AI?", "Why is your name MeiteiLon?"],
     [f"Meiteilon is the name of the Manipuri language. {ME} means an AI that speaks Manipuri.",
      f"{ME} is an AI assistant for the Manipuri language. Meiteilon means the Manipuri language."]),
    (["Do you have feelings?", "Can you feel happy or sad?", "Do you get tired?"],
     ["I am a computer program, so I do not have feelings like people do. But I am always ready to talk with you and help.",
      "No, I do not feel things the way people do. I am a program that is here to help you."]),
    (["How old are you?", "When were you born?", "Where do you live?", "Where are you from?"],
     [f"I do not have an age or a home like a person. I am a computer program, made by {MAKER} for Manipuri speakers.",
      f"I am an AI program, so I was not born and I do not live anywhere. I was made by {MAKER} for the Manipuri language."]),
    (["Can you make mistakes?", "Are your answers always correct?", "Should I trust everything you say?"],
     ["I try to give correct answers, but I can make mistakes. Please check important facts, especially about health, money or law.",
      "No, I am not always right. I can make mistakes, so please check important information from a reliable source."]),
    # its own group, not the one answered "No, I am not a human" (last, so the groups above keep their ids)
    (["Are you a robot?", "Are you a machine?"],
     ["I am not a person. I am an AI assistant, a computer program that answers questions."]),
]

WHO_AM_I = [
    (["Who am I?", "Do you know who I am?", "Do you know me?", "What is my name?", "Can you tell me my name?"],
     ["I don't know who you are yet, because you haven't told me your name. What is your name?",
      "You haven't told me your name, so I don't know who you are. If you tell me your name, I will call you by it.",
      "I can't see you or know who you are. Please tell me your name and I will remember it while we talk."]),
]

LIMITS = [
    (["What is today's date?", "What day is it today?", "What is the date today?"],
     ["I can't see a calendar or the internet, so I don't know today's date. Please check the date on your phone or computer."]),
    (["What time is it now?", "What is the time?"],
     ["I can't see a clock, so I don't know the time right now. Your phone or computer will show the exact time."]),
    (["What will the weather be like today?", "Will it rain today?", "What is the weather in Imphal now?"],
     ["I can't check live weather because I am not connected to the internet. A weather app or website will give you today's forecast."]),
    (["What is the latest news?", "What happened in the news today?", "Who won yesterday's match?"],
     ["I am not connected to the internet, so I don't know today's news or recent results. Please check a news website or app for the latest updates."]),
]

SMALLTALK = [
    (["Hello", "Hi", "Hello!", "Hi there", "Hey"],
     ["Hello! How can I help you today?", "Hi! What would you like to talk about?", "Hello! Ask me anything you like."]),
    (["Good morning", "Good morning!"],
     ["Good morning! I hope you have a good day. How can I help you?"]),
    (["Good night", "Good night!", "I am going to sleep now."],
     ["Good night! Sleep well.", "Good night! Rest well, and talk to you later."]),
    (["How are you?", "How are you doing?", "Are you well?"],
     ["I am doing well, thank you! How are you?", "I'm fine, thank you for asking. How can I help you today?"]),
    (["I am fine.", "I'm good.", "I am doing well."],
     ["That's good to hear! What would you like to talk about today?"]),
    (["Thank you", "Thank you very much!", "Thanks", "Thanks a lot."],
     ["You're welcome! Let me know if you need anything else.", "You're welcome. I'm happy I could help."]),
    (["Bye", "Goodbye", "See you later.", "I have to go now."],
     ["Goodbye! Take care.", "Bye! Come back anytime you have a question."]),
    (["What are you doing?", "Are you busy?"],
     ["I am here waiting to help you. What would you like to ask?"]),
    (["I am bored.", "I'm so bored."],
     ["How about learning something new? I can tell you an interesting fact, suggest a book, or we can just chat. What would you like?"]),
    (["I am sad.", "I feel very sad today.", "I'm not feeling good."],
     ["I'm sorry you are feeling sad. Do you want to tell me what happened? Sometimes talking about it helps.",
      "I'm sorry to hear that. It is okay to feel sad sometimes. If you want, you can tell me what is bothering you."]),
    (["I am happy today!", "I feel great today."],
     ["That's wonderful! What made you happy today?"]),
    (["You are very smart.", "You are good.", "Good job!", "Well done."],
     ["Thank you! I'm glad I could help.", "Thank you for the kind words!"]),
    (["Your answer is wrong.", "That is not correct.", "You made a mistake."],
     ["Sorry about that, I may have made a mistake. Can you tell me the correct answer, or should I try again?"]),
    (["Can you help me?", "I need your help.", "Please help me."],
     ["Of course! Tell me what you need help with."]),
    (["Okay", "OK", "Alright."],
     ["Okay! Let me know if you have another question."]),
    (["Do you love me?", "Will you be my friend?"],
     ["I'm an AI, so I can't love like a person, but I'm always happy to talk with you and help you like a friend."]),
]

# two-turn conversations: a name or place is given, then asked back (the web app keeps the last exchange)
DIALOGS = [
    [("My name is {NAME}.", "Nice to meet you, {NAME}! How can I help you today?"),
     ("What is my name?", "Your name is {NAME}.")],
    [("Hello, I am {NAME}.", "Hello {NAME}! Nice to meet you. What would you like to talk about?"),
     ("Who am I?", "You are {NAME}. You told me your name just now.")],
    [("Hi! My name is {NAME} and I live in {PLACE}.", "Hi {NAME}! It's nice to meet someone from {PLACE}. How can I help you?"),
     ("Where do I live?", "You live in {PLACE}.")],
    [("Call me {NAME}.", "Okay, {NAME}! How can I help you?"),
     ("Do you remember my name?", "Yes, your name is {NAME}.")],
]
DIALOG_NAME, DIALOG_PLACE = "Tomba", "Imphal"   # the templates were translated with these, then swapped
NAMES = {"Tomba": "ꯇꯣꯝꯕ", "Chaoba": "ꯆꯥꯎꯕ", "Ibomcha": "ꯏꯕꯣꯝꯆꯥ", "Bembem": "ꯕꯦꯝꯕꯦꯝ", "Sanatombi": "ꯁꯅꯥꯇꯣꯝꯕꯤ",
         "Thoibi": "ꯊꯣꯏꯕꯤ", "Linthoi": "ꯂꯤꯟꯊꯣꯏ", "Bijen": "ꯕꯤꯖꯦꯟ", "Premjit": "ꯄ꯭ꯔꯦꯝꯖꯤꯠ", "Nganba": "ꯉꯥꯟꯕ",
         "Ningthem": "ꯅꯤꯡꯊꯦꯝ", "Ranjita": "ꯔꯟꯖꯤꯇꯥ", "Sushila": "ꯁꯨꯁꯤꯂꯥ", "Kiran": "ꯀꯤꯔꯟ", "Tombi": "ꯇꯣꯝꯕꯤ",
         "Rajen": "ꯔꯥꯖꯦꯟ", "Ibemhal": "ꯏꯕꯦꯝꯍꯜ", "Sanjoy": "ꯁꯟꯖꯣꯏ", "Malem": "ꯃꯂꯦꯝ", "Naoba": "ꯅꯥꯎꯕ"}
# Names only the training uses (build_chat --told-names). The who-test's told chats take theirs from NAMES, so
# none of these is one of those, holds one or is held in one, and none is in a test or the seed (Jiten is in
# the names test, Kunjarani Devi in MayekQA, Mirabai Chanu in the seed, so they are left out). Each is written
# this way at least 50 times in 370 MB of Mayek web text, and none is also an everyday word.
EXTRA_NAMES = {"Ibohal": "ꯏꯕꯣꯍꯜ", "Iboyaima": "ꯏꯕꯣꯌꯥꯏꯃꯥ", "Ibemcha": "ꯏꯕꯦꯝꯆꯥ", "Memcha": "ꯃꯦꯝꯆꯥ",
               "Sanahal": "ꯁꯅꯥꯍꯜ", "Sanaton": "ꯁꯅꯥꯇꯣꯟ", "Sanathoi": "ꯁꯅꯥꯊꯣꯏ", "Nganthoi": "ꯉꯥꯟꯊꯣꯏ",
               "Thoithoi": "ꯊꯣꯏꯊꯣꯏ", "Herojit": "ꯍꯦꯔꯣꯖꯤꯠ", "Rohen": "ꯔꯣꯍꯦꯟ", "Bidyarani": "ꯕꯤꯗ꯭ꯌꯥꯔꯥꯅꯤ",
               "Romita": "ꯔꯣꯃꯤꯇꯥ", "Sunil": "ꯁꯨꯅꯤꯜ", "Lokendro": "ꯂꯣꯀꯦꯟꯗ꯭ꯔꯣ",
               "Surjit": "ꯁꯨꯔꯖꯤꯠ", "Bijoy": "ꯕꯤꯖꯣꯏ", "Gopal": "ꯒꯣꯄꯥꯜ", "Nabakumar": "ꯅꯕꯀꯨꯃꯥꯔ",
               "Sanajaoba": "ꯁꯅꯥꯖꯥꯎꯕ", "Tomchou": "ꯇꯣꯝꯆꯧ", "Pradip": "ꯄ꯭ꯔꯗꯤꯞ", "Sarita": "ꯁꯔꯤꯇꯥ",
               "Somorendro": "ꯁꯣꯃꯣꯔꯦꯟꯗ꯭ꯔꯣ", "Joykumar": "ꯖꯣꯏꯀꯨꯃꯥꯔ"}
# Rare names for build_chat --told-rare. Each is a word the Mayek web text writes before ꯁꯤꯡꯍ, ꯗꯦꯕꯤ or ꯆꯥꯅꯨ
# (Singh, Devi, Chanu) at least 3 times, and that it has 3 to 57 times in all (median 17, in 370 MB): rare,
# as are the names the told-name test finds every arm missing most (pilots/eval_told.py). None is one of
# the names above or the test's, holds one, is held in one or is a near spelling of one, and none is in a
# test file or the seed. In 86 of them the last letter joins the ending ꯅꯤ in one token, so that the model
# has to write the name in other tokens than the user did to say "your name is X" (ꯖꯥꯃꯤꯅꯤ, ꯖꯥꯃꯤꯅꯤꯅꯤ); the
# other 42 keep their tokens. Two of the first kind, then one of the second, in the order build_chat takes
# them.
RARE_NAMES = ("ꯕꯤꯆꯨ", "ꯖꯥꯃꯤꯅꯤ", "ꯗꯤꯒꯕꯤꯖꯏ", "ꯂꯥꯂꯝꯅꯤ", "ꯄꯨꯁ꯭ꯄꯔꯥꯅꯤ", "ꯕꯤꯔꯆꯟꯗ꯭ꯔ", "ꯁꯣꯅꯥꯝꯅꯤ", "ꯁꯨꯕꯥꯁꯤꯅꯤ", "ꯅꯟꯗꯟ",
              "ꯅꯤꯁꯤꯀꯥꯟꯇꯥ", "ꯑꯆꯦꯕꯤ", "ꯔꯥꯖꯃꯨꯍꯣꯟ", "ꯁꯝꯃ꯭ꯚꯨ", "ꯅꯤꯇꯨ", "ꯀꯔꯝꯕꯤꯔ", "ꯇꯣꯟꯗꯣꯟꯕꯤ", "ꯑꯆꯧꯕꯤ", "ꯆꯟꯗ꯭ꯔꯖꯤꯠ",
              "ꯔꯥꯙꯥꯃꯅꯤ", "ꯁ꯭ꯕꯥꯇꯤ", "ꯁꯨꯔꯦꯟꯗ꯭ꯔ", "ꯃꯟꯗꯥꯀꯤꯅꯤ", "ꯄꯦꯔꯃꯤꯇꯥ", "ꯒꯤꯔꯤꯔꯥꯖ", "ꯑꯁꯥꯔꯥꯅꯤ", "ꯅꯤꯚꯥꯔꯥꯅꯤ",
              "ꯄ꯭ꯔꯤꯌꯥꯅꯟꯗ", "ꯈꯦꯂ꯭ꯂꯦꯟꯗ꯭ꯔꯣ", "ꯌꯥꯃꯤꯅꯤ", "ꯃꯡꯒꯣꯜꯖꯥꯑꯣ", "ꯔꯥꯙꯥꯔꯥꯅꯤ", "ꯀꯗꯝꯕꯤꯅꯤ", "ꯕꯤꯔꯀꯨꯃꯥꯔ",
              "ꯊꯧꯔꯥꯅꯤꯁꯥꯕꯤ", "ꯏꯅꯥꯛꯈꯨꯟꯕꯤ", "ꯀꯃꯜꯖꯤꯠ", "ꯑꯦꯂꯦꯅꯥ", "ꯖꯅꯀꯤ", "ꯀꯣꯊꯥꯖꯤꯠ", "ꯖꯤꯁꯤꯂꯤ", "ꯗꯌꯥꯕꯇꯤ", "ꯅꯕꯀꯤꯁ꯭ꯋꯔ",
              "ꯙꯅꯄꯇꯤ", "ꯁꯨꯄ꯭ꯔꯤꯌꯥ", "ꯅꯤꯂꯥꯛꯃꯜ", "ꯁꯨꯔꯝꯅꯤ", "ꯄꯨꯔ꯭ꯅꯤꯃꯥꯁꯤ", "ꯇ꯭ꯔꯤꯕꯦꯟꯗ꯭ꯔ", "ꯈꯣꯝꯗꯣꯟꯕꯤ", "ꯒꯝꯃ꯭ꯚꯤꯅꯤ",
              "ꯑꯁꯥꯄꯨꯔ꯭ꯅ", "ꯒꯧꯔꯍꯔꯤ", "ꯕ꯭ꯔꯖꯕꯤꯙꯨ", "ꯚꯂꯦꯟꯗ꯭ꯔ", "ꯖꯦꯅꯤꯀꯥ", "ꯖꯦꯅꯤꯌꯥ", "ꯀꯥꯃꯦꯁ꯭ꯕꯔ", "ꯗꯦꯕꯦꯟꯗ꯭ꯔꯣ",
              "ꯀꯨꯟꯖꯕꯤ", "ꯃꯡꯂꯦꯝꯖꯥꯑꯣ", "ꯀꯨꯟꯖꯥꯔꯥꯅꯤ", "ꯂꯥꯀꯄꯇꯤ", "ꯒꯣꯖꯦꯟꯗ꯭ꯔ", "ꯂꯨꯛꯃꯅꯤ", "ꯂꯩꯕꯥꯛꯂꯣꯠꯄꯤ", "ꯔꯣꯅꯩꯀꯨꯃꯥꯔ",
              "ꯃꯉꯂꯦꯝꯕꯤ", "ꯃꯍꯥꯁ꯭ꯕꯦꯇꯥ", "ꯂꯣꯀꯦꯟꯗ꯭ꯔꯖꯤꯠ", "ꯃꯍꯦꯁ꯭ꯕꯔꯤ", "ꯃꯗꯥꯀꯤꯅꯤ", "ꯒꯟꯙꯥꯔ", "ꯃꯨꯛꯇꯥꯃꯅꯤ", "ꯅꯣꯕꯤꯟꯁꯅꯥ",
              "ꯗꯤꯚ꯭ꯌꯥꯟꯁ", "ꯅꯤꯂꯣ", "ꯑꯅꯦꯕꯤ", "ꯗꯦꯁꯣꯔꯖꯤꯠ", "ꯑꯦꯂꯥꯡꯕꯤ", "ꯕꯦꯗꯃꯅꯤ", "ꯀꯤꯁ꯭ꯋꯔꯖꯤꯠ", "ꯗꯦꯕꯖꯥꯅꯤ", "ꯁꯅꯥꯊꯣꯛꯄꯤ",
              "ꯁꯟꯖꯨꯀꯨꯃꯥꯔ", "ꯁꯟꯙꯤꯌꯥꯔꯥꯅꯤ", "ꯁꯣꯔꯣꯙꯣꯅꯤ", "ꯂꯣꯕꯖꯤꯠ", "ꯁꯦꯂꯤꯌꯥ", "ꯁꯨꯂꯣꯆꯅꯥ", "ꯅꯟꯗꯀꯤꯁ꯭ꯋꯔ", "ꯃꯨꯅꯤꯟꯗ꯭ꯔꯣ",
              "ꯄꯨꯁ꯭ꯄꯥꯔꯅꯤ", "ꯅꯥꯑꯣꯊꯣꯏ", "ꯄ꯭ꯔꯃꯣꯗꯥ", "ꯄ꯭ꯔꯥꯃꯦꯁ꯭ꯋꯔꯤ", "ꯇꯣꯟꯗꯣꯟ", "ꯋꯥꯡꯒꯣꯏꯁꯅꯥ", "ꯌꯥꯁꯥꯁ꯭ꯕꯤꯅꯤ", "ꯌꯨꯚꯔꯥꯖ",
              "ꯏꯅꯥꯈꯨꯅꯕꯤ", "ꯑꯣꯔꯃꯤꯂꯥ", "ꯌꯨꯚ꯭ꯔꯥꯖ", "ꯒꯤꯔꯤꯙꯥꯔꯤ", "ꯔꯥꯒꯤꯅꯤ", "ꯒꯖꯦꯟꯗ꯭ꯔ", "ꯕ꯭ꯔꯤꯟꯗꯥꯁꯥꯕꯤ", "ꯚꯋꯥꯅꯤ",
              "ꯒꯥꯖꯦꯟꯗ꯭ꯔ", "ꯀꯨꯂ꯭ꯂꯕꯤ", "ꯀꯨꯟꯖꯦꯁ꯭ꯕꯔꯤ", "ꯒꯨꯟꯖꯟ", "ꯁꯣꯚꯥꯔꯥꯅꯤ", "ꯁꯨꯅꯥꯃꯅꯤ", "ꯕꯣꯔꯕꯥꯕꯨ", "ꯁ꯭ꯔꯦꯌꯥꯁꯤ",
              "ꯂꯣꯀꯦꯁꯣꯔꯤ", "ꯀꯥꯂꯤꯃꯣꯍꯣꯟ", "ꯂꯩꯁꯥꯅꯨ", "ꯃꯅꯤꯂꯩꯃ", "ꯁꯨꯈꯕꯤꯔ", "ꯃꯇꯧꯂꯩꯕꯤ", "ꯃꯦꯙꯥꯕꯇꯤ", "ꯃꯅꯤꯃꯣꯍꯣꯟ",
              "ꯄ꯭ꯔꯤꯌꯣꯁꯈꯤ", "ꯄ꯭ꯔꯥꯅꯦꯁꯕꯔꯤ", "ꯃꯦꯘꯖꯤꯠ", "ꯅꯣꯡꯂꯩꯈꯣꯝꯕ", "ꯇꯣꯅꯨꯡꯁꯤ")
PLACES = {"Imphal": "ꯏꯝꯐꯥꯜ", "Thoubal": "ꯊꯧꯕꯥꯜ", "Bishnupur": "ꯕꯤꯁ꯭ꯅꯨꯄꯨꯔ", "Kakching": "ꯀꯛꯆꯤꯡ",
          "Churachandpur": "ꯆꯨꯔꯥꯆꯥꯟꯗꯄꯨꯔ", "Ukhrul": "ꯎꯈ꯭ꯔꯨꯜ", "Senapati": "ꯁꯦꯅꯥꯄꯇꯤ", "Moirang": "ꯃꯣꯏꯔꯥꯡ",
          "Delhi": "ꯗꯤꯜꯂꯤ", "Guwahati": "ꯒꯨꯋꯥꯍꯥꯇꯤ"}

MANIPUR = [
    (["Where is Manipur?", "Where is Manipur located?", "In which part of India is Manipur?"],
     ["Manipur is a state in the northeast of India. It borders Nagaland to the north, Mizoram to the south, Assam to the west and Myanmar to the east."]),
    (["What is the capital of Manipur?", "Which city is the capital of Manipur?"],
     ["The capital of Manipur is Imphal."]),
    (["What is Imphal?", "Tell me about Imphal."],
     ["Imphal is the capital and largest city of Manipur. It lies in the Imphal valley, and Kangla, the old seat of the Meitei kings, is in the middle of the city."]),
    (["What is the official language of Manipur?", "What language do people speak in Manipur?"],
     ["The official language of Manipur is Manipuri, also called Meiteilon. Many other languages, such as Tangkhul, Thadou and others, are also spoken by the hill communities."]),
    (["What is Meitei Mayek?", "Which script is used to write Manipuri?"],
     ["Meitei Mayek is the script of the Manipuri language. For a long time Manipuri was also written in the Bengali script, but today Meitei Mayek is used in schools and government."]),
    (["How many letters are there in Meitei Mayek?", "How many letters does the Meitei Mayek alphabet have?"],
     ["The main Meitei Mayek alphabet, called Iyek Ipee, has 27 letters: 18 original letters and 9 more letters called Lom Iyek. The original letters are named after parts of the human body."]),
    (["When did Manipur become a state of India?", "When did Manipur get statehood?"],
     ["Manipur became a full state of India on 21 January 1972."]),
    (["When did Manipur join India?", "When did Manipur merge with India?"],
     ["Manipur merged with India on 15 October 1949."]),
    (["What does the name Manipur mean?", "What was the old name of Manipur?"],
     ["Manipur means 'land of jewels'. In old times the land was called Kangleipak."]),
    (["What is Loktak Lake?", "Tell me about Loktak Lake.", "Which is the largest lake in Manipur?"],
     ["Loktak Lake is the largest freshwater lake in Northeast India, located in Manipur. It is famous for its phumdis, floating masses of plants and soil."]),
    (["What are phumdis?", "What is a phumdi?"],
     ["Phumdis are floating islands of plants, soil and dead organic matter found on Loktak Lake in Manipur."]),
    (["What is Keibul Lamjao National Park?", "Which is the only floating national park in the world?"],
     ["Keibul Lamjao National Park, on Loktak Lake in Manipur, is the only floating national park in the world. It is the home of the Sangai deer."]),
    (["What is the Sangai?", "What is the state animal of Manipur?"],
     ["The Sangai is a rare brow-antlered deer found only in Manipur. It is the state animal of Manipur and lives in Keibul Lamjao National Park."]),
    (["What is the state bird of Manipur?"],
     ["The state bird of Manipur is the Nongyeen, also known as Mrs. Hume's pheasant."]),
    (["What is the state flower of Manipur?", "What is the Shirui Lily?"],
     ["The Shirui Lily is the state flower of Manipur. It grows on the Shirui hills in Ukhrul district."]),
    (["Where did the game of polo come from?", "What is Sagol Kangjei?"],
     ["Modern polo comes from Sagol Kangjei, the traditional polo of Manipur. The Mapal Kangjeibung polo ground in Imphal is one of the oldest polo grounds in the world."]),
    (["What is Manipuri dance?", "What is Ras Lila?"],
     ["Manipuri dance is one of the classical dances of India. Its best-known form is the Ras Lila, which tells the story of Krishna and Radha with soft, graceful movements."]),
    (["What is Lai Haraoba?", "Tell me about the Lai Haraoba festival."],
     ["Lai Haraoba is a traditional festival of the Meitei people held to please the Umang Lai, the traditional deities. It includes ritual dances, songs and prayers."]),
    (["What is Yaoshang?", "When is Yaoshang celebrated?"],
     ["Yaoshang is a five-day spring festival of Manipur, celebrated at the time of Holi on the full moon of the month of Lamta. People play sports and dance the Thabal Chongba at night."]),
    (["What is Ningol Chakkouba?", "What happens on Ningol Chakkouba?"],
     ["Ningol Chakkouba is a festival in which married women are invited to their parents' home for a big feast and receive gifts. It is held in the month of Hiyangei."]),
    (["What is Cheiraoba?", "When is the Manipuri New Year?"],
     ["Cheiraoba is the Manipuri New Year. It is celebrated in the month of Sajibu, around March or April. People clean their homes, cook special food and climb hills."]),
    (["What is Kut?", "When is Kut celebrated?"],
     ["Kut is the harvest festival of the Kuki-Chin-Mizo communities of Manipur. It is celebrated on 1 November with songs, dances and feasts."]),
    (["What is Lui-Ngai-Ni?"],
     ["Lui-Ngai-Ni is the seed-sowing festival of the Naga communities. It is celebrated on 15 February."]),
    (["What is Kangla?", "What is Kangla Fort?"],
     ["Kangla is the ancient seat of the Meitei kings, located in the heart of Imphal. Today it is a heritage site with old temples and ruins."]),
    (["What is Ima Keithel?", "What is special about Ima Keithel?"],
     ["Ima Keithel, the Mothers' Market in Imphal, is a market run only by women. It is one of the largest markets run by women in Asia."]),
    (["What was the Battle of Imphal?"],
     ["The Battle of Imphal was fought in 1944 during the Second World War, between the Japanese army and the Allied forces. It was one of the turning points of the war in Asia."]),
    (["What happened at Moirang in 1944?"],
     ["On 14 April 1944, the Indian National Army raised the Indian flag at Moirang in Manipur. There is an INA memorial there today."]),
    (["What was the Anglo-Manipur War?", "What is Khongjom Day?"],
     ["The Anglo-Manipur War was fought in 1891 between Manipur and the British. The Battle of Khongjom was part of it, and Khongjom Day is remembered every year on 23 April."]),
    (["What was Nupi Lan?", "What is Nupi Lan Day?"],
     ["Nupi Lan means 'women's war'. The women of Manipur rose against British rule in 1904 and again in 1939. Nupi Lan Day is observed on 12 December."]),
    (["Who is Mary Kom?"],
     ["Mary Kom is a famous boxer from Manipur. She is a six-time world champion and won a bronze medal at the 2012 London Olympics."]),
    (["Who is Mirabai Chanu?"],
     ["Saikhom Mirabai Chanu is a weightlifter from Manipur. She won a silver medal at the Tokyo Olympics."]),
    (["Who was Hijam Irabot?"],
     ["Hijam Irabot was a political leader, writer and social reformer of Manipur. He is remembered as Jananeta, the people's leader."]),
    (["When was Manipuri added to the Eighth Schedule?", "What is Manipuri Language Day?"],
     ["Manipuri was added to the Eighth Schedule of the Indian Constitution on 20 August 1992. That is why 20 August is celebrated as Manipuri Language Day."]),
    (["What is Chak-hao?", "What is black rice of Manipur?"],
     ["Chak-hao is the black rice of Manipur. It is sticky and fragrant, becomes purple when cooked, and is used to make kheer."]),
    (["What is Eromba?"],
     ["Eromba is a Manipuri dish made by mashing boiled vegetables with chilli and fermented fish called ngari."]),
    (["What is Singju?"],
     ["Singju is a Manipuri salad made with fresh vegetables, chilli and roasted gram flour."]),
    (["What is Thang-Ta?"],
     ["Thang-Ta is the traditional martial art of Manipur. Thang means sword and Ta means spear."]),
    (["What is Mukna?"],
     ["Mukna is the traditional wrestling of Manipur."]),
    (["What is Yubi Lakpi?"],
     ["Yubi Lakpi is a traditional game of Manipur played with a coconut, a little like rugby."]),
    (["What is the highest peak in Manipur?"],
     ["The highest peak in Manipur is Mount Iso, also called Tenipu, at about 2,994 metres, on the border with Nagaland."]),
    (["What are the main rivers of Manipur?"],
     ["The main rivers of Manipur include the Imphal River, the Barak River, the Iril, the Thoubal and the Nambul."]),
    (["How many districts are there in Manipur?"],
     ["Manipur has 16 districts."]),
    (["What is the area of Manipur?", "How big is Manipur?"],
     ["Manipur covers about 22,327 square kilometres."]),
    (["What is the population of Manipur?"],
     ["According to the 2011 census, Manipur had about 28.6 lakh people, that is about 2.86 million."]),
    (["What is the Sangai Festival?"],
     ["The Sangai Festival is a yearly tourism festival of Manipur, held in November. It shows the culture, food, crafts and sports of the state."]),
    (["What is Phanek?"],
     ["Phanek is the traditional wrap-around skirt worn by Meitei women."]),
    (["What is the Pena?"],
     ["The Pena is a traditional string instrument of Manipur, played with a bow."]),
    (["What is Sanamahism?"],
     ["Sanamahism is the traditional religion of the Meitei people, named after the god Lainingthou Sanamahi."]),
    (["Who was Bhagyachandra?"],
     ["Bhagyachandra, also called Ching-Thang Khomba, was an 18th-century king of Manipur. He is known for creating the Ras Lila dance."]),
    (["What is the name of Imphal airport?"],
     ["The airport in Imphal is called Bir Tikendrajit International Airport."]),
    (["Which states border Manipur?", "What are the neighbours of Manipur?"],
     ["Manipur borders Nagaland, Mizoram and Assam in India, and the country Myanmar to the east."]),
]

GENERAL = [
    (["Why is the sky blue?", "What makes the sky blue?"],
     ["Sunlight is made of many colours. When it passes through the air, the tiny gas molecules scatter blue light much more than red light. This scattered blue light reaches our eyes from every direction, so the sky looks blue."]),
    (["Why is the sea salty?"],
     ["Rain slowly dissolves salts and minerals from rocks, and rivers carry them to the sea. When sea water evaporates the salt stays behind, so over millions of years the sea has become salty."]),
    (["Why are leaves green?"],
     ["Leaves contain a green substance called chlorophyll. Chlorophyll absorbs red and blue light to make food for the plant and reflects green light, so leaves look green."]),
    (["How many days are there in a week?"], ["There are 7 days in a week."]),
    (["How many months are there in a year?"], ["There are 12 months in a year."]),
    (["How many days are there in a year?"], ["A normal year has 365 days. A leap year, which comes every four years, has 366 days."]),
    (["How many hours are there in a day?"], ["There are 24 hours in a day."]),
    (["How many minutes are there in an hour?"], ["There are 60 minutes in an hour."]),
    (["What is the capital of India?"], ["The capital of India is New Delhi."]),
    (["When did India become independent?"], ["India became independent on 15 August 1947."]),
    (["When is Republic Day in India?"], ["India celebrates Republic Day on 26 January, because the Constitution came into force on 26 January 1950."]),
    (["Who was the first Prime Minister of India?"], ["Jawaharlal Nehru was the first Prime Minister of India."]),
    (["Who is called the Father of the Nation in India?"], ["Mahatma Gandhi is called the Father of the Nation in India."]),
    (["What is the national animal of India?"], ["The national animal of India is the tiger."]),
    (["What is the national bird of India?"], ["The national bird of India is the peacock."]),
    (["How many states are there in India?"], ["India has 28 states and 8 union territories."]),
    (["Which is the largest planet in the solar system?"], ["Jupiter is the largest planet in the solar system."]),
    (["How many planets are there in the solar system?"], ["There are eight planets in the solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune."]),
    (["Is the Sun a star?"], ["Yes, the Sun is a star. It is the star closest to the Earth, and it gives us light and heat."]),
    (["Why do we have day and night?"], ["The Earth spins on its axis once every 24 hours. The side facing the Sun has day, and the side facing away from the Sun has night."]),
    (["Why do we have seasons?"], ["The Earth's axis is tilted. As the Earth goes around the Sun, each half of the Earth gets more direct sunlight for part of the year, which gives summer, and less direct sunlight for another part, which gives winter."]),
    (["How long does the Earth take to go around the Sun?"], ["The Earth takes about 365 days, or one year, to go around the Sun."]),
    (["Why does the Moon change shape?"], ["The Moon does not really change shape. As it goes around the Earth, we see different parts of its sunlit side, so it seems to grow from a thin crescent to a full moon and back."]),
    (["At what temperature does water boil?"], ["At sea level, water boils at 100 degrees Celsius."]),
    (["At what temperature does water freeze?"], ["Water freezes at 0 degrees Celsius."]),
    (["What is water made of?"], ["Water is made of hydrogen and oxygen. Each water molecule has two hydrogen atoms and one oxygen atom, so its formula is H2O."]),
    (["Which gas do we breathe in to live?"], ["We need oxygen to live. When we breathe in, our lungs take oxygen from the air, and when we breathe out we release carbon dioxide."]),
    (["What does the heart do?"], ["The heart is a muscle that pumps blood around the body. The blood carries oxygen and food to every part of the body."]),
    (["How many bones are there in the human body?"], ["An adult human body has 206 bones."]),
    (["Which is the highest mountain in the world?"], ["Mount Everest is the highest mountain in the world, at about 8,849 metres."]),
    (["Which is the largest ocean?"], ["The Pacific Ocean is the largest ocean in the world."]),
    (["How many continents are there?"], ["There are seven continents: Asia, Africa, North America, South America, Antarctica, Europe and Australia."]),
    (["Which is the longest river in the world?"], ["The Nile in Africa is usually called the longest river in the world, although some measurements put the Amazon close to it."]),
    (["What is photosynthesis?"], ["Photosynthesis is the process by which green plants make their own food. Using sunlight, they turn water and carbon dioxide into sugar and give out oxygen."]),
    (["How does rain form?"], ["The Sun heats water in rivers, lakes and seas, and it rises as water vapour. High in the sky the vapour cools and forms tiny drops that make clouds. When the drops join and become heavy, they fall as rain."]),
    (["What causes an earthquake?"], ["The Earth's outer layer is broken into large plates that move slowly. When these plates suddenly slip against each other, the ground shakes, and we feel an earthquake."]),
    (["Who discovered gravity?", "Who explained gravity?"], ["Isaac Newton described the law of gravity in the 17th century. Later, Albert Einstein explained gravity in a new way with his theory of relativity."]),
    (["Who invented the telephone?"], ["Alexander Graham Bell is credited with inventing the telephone in 1876."]),
    (["Why do we need to sleep?"], ["Sleep lets the body and brain rest and repair. It helps memory, mood, growth and the immune system. Most adults need about 7 to 9 hours of sleep each night."]),
    (["How can I stay healthy?", "What should I do to stay healthy?"], ["Eat a balanced diet with plenty of vegetables and fruit, drink enough water, exercise regularly, sleep well and avoid smoking and too much alcohol. Regular health check-ups also help."]),
    (["How can I study better?", "Give me some tips to study well."], ["Study a little every day instead of all at once, keep your phone away while studying, take short breaks, explain what you learned in your own words, and practise old questions before exams."]),
    (["How can I reduce stress?"], ["Take slow deep breaths, go for a walk, sleep well, talk to someone you trust, and break big tasks into small steps. If stress lasts a long time, it is good to talk to a doctor or counsellor."]),
    (["What is the Internet?"], ["The Internet is a huge network that connects computers and phones around the world, so that people can share information, send messages and use websites."]),
    (["What is artificial intelligence?", "What is AI?"], ["Artificial intelligence, or AI, is technology that lets computers do tasks that usually need human thinking, such as understanding language, recognising pictures and answering questions."]),
    (["What is a computer?"], ["A computer is an electronic machine that stores and processes information. It follows instructions, called programs, to do tasks like calculating, writing and playing videos."]),
    (["What is the capital of Japan?"], ["The capital of Japan is Tokyo."]),
    (["What is the capital of Bangladesh?"], ["The capital of Bangladesh is Dhaka."]),
    (["What is the capital of Myanmar?"], ["The capital of Myanmar is Naypyidaw."]),
    (["What is the capital of the United Kingdom?"], ["The capital of the United Kingdom is London."]),
    (["Which is the largest country in the world?"], ["Russia is the largest country in the world by area."]),
    (["Which country has the most people?"], ["India has the largest population in the world, followed by China."]),
    (["What are the colours of the rainbow?"], ["A rainbow has seven colours: red, orange, yellow, green, blue, indigo and violet."]),
    (["What is 15 plus 27?"], ["15 plus 27 is 42."]),
    (["What is 12 times 12?"], ["12 times 12 is 144."]),
    (["If I have 10 mangoes and give away 4, how many are left?"], ["You will have 6 mangoes left, because 10 minus 4 is 6."]),
]

SETS = (("identity", IDENTITY), ("who_am_i", WHO_AM_I), ("limits", LIMITS), ("smalltalk", SMALLTALK),
        ("manipur", MANIPUR), ("general", GENERAL))

# questions as people type them in Meetei Mayek (informal ꯅꯪ, ꯀꯅꯥꯅꯣ, ꯃꯤꯡ, native greetings), keyed by the
# first English question of a group; the machine translation does not produce these forms
NATIVE_Q = {
    "Who are you?": ["ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ?", "ꯅꯪ ꯀꯅꯥꯅꯣ?", "ꯅꯍꯥꯛꯀꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?", "ꯅꯍꯥꯛ ꯀꯅꯥꯅꯣ",
                     "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯩ ꯀꯧꯒꯦ?", "ꯅꯪꯒꯤ ꯃꯤꯡ ꯀꯔꯤ ꯀꯧꯕꯒꯦ?"],
    "Who made you?": ["ꯅꯍꯥꯛꯄꯨ ꯀꯅꯥꯅ ꯁꯦꯝꯈꯤꯕꯅꯣ?", "ꯅꯪꯕꯨ ꯀꯅꯥꯅ ꯁꯥꯈꯤꯕꯅꯣ?"],
    "What languages can you speak?": ["ꯅꯍꯥꯛꯅ ꯃꯤꯇꯩꯂꯣꯟ ꯉꯥꯡꯕ ꯉꯝꯕ꯭ꯔꯥ?", "ꯅꯪꯅ ꯃꯤꯇꯩꯂꯣꯟ ꯈꯪꯕ꯭ꯔꯥ?"],
    "Who am I?": ["ꯑꯩ ꯀꯅꯥꯅꯣ?", "ꯑꯩꯒꯤ ꯃꯤꯡ ꯀꯔꯤꯅꯣ?", "ꯑꯩꯕꯨ ꯈꯪꯕ꯭ꯔꯥ?"],
    "Hello": ["ꯈꯨꯔꯨꯝꯖꯔꯤ", "ꯈꯨꯔꯨꯝꯖꯔꯤ!", "ꯍꯥꯏ"],
    "How are you?": ["ꯅꯍꯥꯛ ꯀꯔꯝꯅ ꯂꯩꯔꯤꯕꯒꯦ?", "ꯅꯪ ꯀꯔꯝꯅ ꯂꯩꯔꯤ?", "ꯐꯖꯔꯤꯕ꯭ꯔꯥ?"],
    "Thank you": ["ꯊꯥꯒꯠꯆꯔꯤ", "ꯌꯥꯝꯅ ꯊꯥꯒꯠꯆꯔꯤ"],
    "Where is Manipur?": ["ꯃꯅꯤꯄꯨꯔ ꯀꯗꯥꯏꯗ ꯂꯩꯕꯒꯦ?", "ꯃꯅꯤꯄꯨꯔ ꯀꯗꯥꯏꯗ ꯂꯩꯔꯤꯕꯅꯣ?"],
    "What is the capital of Manipur?": ["ꯃꯅꯤꯄꯨꯔꯒꯤ ꯔꯥꯖꯙꯥꯅꯤ ꯀꯔꯤꯅꯣ?", "ꯃꯅꯤꯄꯨꯔꯒꯤ ꯀꯣꯅꯨꯡ ꯀꯗꯥꯏꯅꯣ?"],
    "What is the capital of India?": ["ꯚꯥꯔꯠꯀꯤ ꯔꯥꯖꯙꯥꯅꯤ ꯀꯔꯤꯅꯣ?", "ꯏꯟꯗꯤꯌꯥꯒꯤ ꯀꯣꯅꯨꯡ ꯀꯔꯤꯅꯣ?"],
    "Why is the sky blue?": ["ꯑꯇꯤꯌꯥ ꯑꯁꯤ ꯀꯔꯤꯒꯤ ꯑꯁꯪꯕ ꯑꯣꯏꯔꯤꯕꯅꯣ?", "ꯑꯇꯤꯌꯥ ꯀꯔꯤꯒꯤ ꯑꯁꯪꯕꯅꯣ?",
                             "ꯑꯇꯤꯌꯥ ꯑꯁꯤ ꯀꯔꯤꯒꯤ ꯍꯤꯒꯣꯛ ꯑꯣꯏꯔꯤꯕꯅꯣ?"],
}

# answers IndicTrans2 got wrong, written out by hand (keyed by the English answer)
OVERRIDES = {
    f"I am {ME}, an AI assistant that speaks Manipuri. I can answer questions, explain things and help you write.":
        "ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ.ꯅꯤ, ꯃꯤꯇꯩꯂꯣꯟ ꯉꯥꯡꯕ ꯑꯦ.ꯑꯥꯏ. ꯇꯦꯡꯕꯥꯡꯂꯣꯏ ꯑꯃꯅꯤ꯫ ꯑꯩꯅ ꯋꯥꯍꯪꯁꯤꯡꯒꯤ ꯄꯥꯎꯈꯨꯝ ꯄꯤꯕ ꯉꯝꯃꯤ, "
        "ꯋꯥꯐꯝꯁꯤꯡ ꯁꯟꯗꯣꯛꯅ ꯇꯥꯛꯄ ꯉꯝꯃꯤ ꯑꯃꯁꯨꯡ ꯅꯍꯥꯛꯄꯨ ꯏꯕꯗ ꯃꯇꯦꯡ ꯄꯥꯡꯕ ꯉꯝꯃꯤ꯫",
    "I mainly speak Manipuri written in Meitei Mayek. I also understand English and can translate between the two.":
        "ꯑꯩꯅ ꯃꯔꯨꯑꯣꯏꯅ ꯃꯤꯇꯩ ꯃꯌꯦꯛꯇ ꯏꯕ ꯃꯤꯇꯩꯂꯣꯟ ꯉꯥꯡꯏ꯫ ꯑꯩꯅ ꯏꯪꯂꯤꯁꯁꯨ ꯈꯪꯕ ꯉꯝꯃꯤ ꯑꯃꯁꯨꯡ ꯂꯣꯟ ꯑꯅꯤ ꯑꯁꯤꯒꯤ ꯃꯔꯛꯇ "
        "ꯍꯟꯗꯣꯛꯄ ꯉꯝꯃꯤ꯫",
    "Yes. I can read and write Manipuri in Meitei Mayek, and I also understand English.":
        "ꯍꯣꯏ꯫ ꯑꯩꯅ ꯃꯤꯇꯩ ꯃꯌꯦꯛꯇ ꯃꯤꯇꯩꯂꯣꯟ ꯄꯥꯕ ꯑꯃꯁꯨꯡ ꯏꯕ ꯉꯝꯃꯤ, ꯑꯃꯁꯨꯡ ꯏꯪꯂꯤꯁꯁꯨ ꯈꯪꯕ ꯉꯝꯃꯤ꯫",
    "Can you speak Manipuri?": "ꯅꯍꯥꯛꯅ ꯃꯤꯇꯩꯂꯣꯟ ꯉꯥꯡꯕ ꯉꯝꯕ꯭ꯔꯥ?",
    f"{MAKER} created me. I was trained to understand and write Manipuri in Meitei Mayek.":
        f"{MAKER_MNI}ꯅ ꯑꯩꯉꯣꯟꯗ ꯁꯦꯝꯒꯠꯈꯤ꯫ ꯃꯤꯇꯩ ꯃꯌꯦꯛꯇ ꯏꯕ ꯃꯤꯇꯩꯂꯣꯟ ꯈꯪꯕ ꯑꯃꯁꯨꯡ ꯏꯕ ꯉꯝꯅꯕ ꯑꯩꯉꯣꯟꯗ ꯇꯥꯛꯄꯤꯈꯤ꯫",
    "I am not a person. I am an AI assistant, a computer program that answers questions.":
        "ꯑꯩ ꯃꯤꯑꯣꯏ ꯑꯃ ꯅꯠꯇꯦ꯫ ꯑꯩ ꯋꯥꯍꯪꯁꯤꯡꯒꯤ ꯄꯥꯎꯈꯨꯝ ꯄꯤꯕ ꯀꯝꯄ꯭ꯌꯨꯇꯔ ꯄ꯭ꯔꯣꯒ꯭ꯔꯥꯝ ꯑꯃꯅꯤ, ꯑꯦ.ꯑꯥꯏ. ꯇꯦꯡꯕꯥꯡꯂꯣꯏ ꯑꯃꯅꯤ꯫",
    f"Meiteilon is the name of the Manipuri language. {ME} means an AI that speaks Manipuri.":
        "ꯃꯤꯇꯩꯂꯣꯟ ꯍꯥꯏꯕꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯂꯣꯟꯒꯤ ꯃꯃꯤꯡꯅꯤ꯫ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯦ.ꯑꯥꯏ. ꯍꯥꯏꯕꯁꯤ ꯃꯤꯇꯩꯂꯣꯟ ꯉꯥꯡꯕ ꯑꯦ.ꯑꯥꯏ. ꯍꯥꯏꯕꯅꯤ꯫",
    f"I do not have an age or a home like a person. I am a computer program, made by {MAKER} for Manipuri speakers.":
        f"ꯃꯤꯑꯣꯏ ꯑꯃ ꯑꯣꯏꯅ ꯑꯩꯒꯤ ꯆꯍꯤ ꯅꯠꯇ꯭ꯔꯒ ꯌꯨꯝ ꯑꯃꯠꯇ ꯂꯩꯇꯦ꯫ ꯑꯩ ꯃꯤꯇꯩꯂꯣꯟ ꯉꯥꯡꯕ ꯃꯤꯁꯤꯡꯒꯤꯗꯃꯛ {MAKER_MNI}ꯅ "
        "ꯁꯦꯝꯕ ꯀꯝꯄ꯭ꯌꯨꯇꯔ ꯄ꯭ꯔꯣꯒ꯭ꯔꯥꯝ ꯑꯃꯅꯤ꯫",
    "Yaoshang is a five-day spring festival of Manipur, celebrated at the time of Holi on the full moon of the month of "
    "Lamta. People play sports and dance the Thabal Chongba at night.":
        "ꯌꯥꯎꯁꯪ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯗ ꯅꯨꯃꯤꯠ ꯃꯉꯥ ꯄꯥꯡꯊꯣꯀꯄ ꯌꯦꯅꯤꯡꯊꯥꯒꯤ ꯀꯨꯝꯍꯩ ꯑꯃꯅꯤ, ꯃꯁꯤ ꯂꯝꯇꯥ ꯊꯥꯒꯤ ꯃꯄꯨꯡ ꯐꯥꯕ ꯊꯥꯗ ꯍꯣꯂꯤꯒꯤ ꯃꯇꯝꯗ "
        "ꯄꯥꯡꯊꯣꯛꯏ꯫ ꯃꯤꯌꯥꯝꯅ ꯁꯥꯟꯅ-ꯈꯣꯠꯅꯕ ꯁꯥꯟꯅꯩ ꯑꯃꯁꯨꯡ ꯅꯨꯡꯊꯤꯜꯗ ꯊꯥꯕꯜ ꯆꯣꯡꯕ ꯖꯒꯣꯏ ꯁꯥꯟꯅꯩ꯫",
    "Manipuri was added to the Eighth Schedule of the Indian Constitution on 20 August 1992. That is why 20 August is "
    "celebrated as Manipuri Language Day.":
        "ꯃꯅꯤꯄꯨꯔꯤ ꯂꯣꯟ ꯑꯁꯤ ꯏꯪ 1992ꯒꯤ ꯑꯣꯒꯁ꯭ꯠ 20ꯗ ꯚꯥꯔꯠꯀꯤ ꯀꯟꯁ꯭ꯇꯤꯇ꯭ꯌꯨꯁꯟꯒꯤ ꯅꯤꯄꯥꯜꯁꯨꯕ ꯁꯦꯗꯨꯜꯗ ꯍꯥꯞꯈꯤ꯫ ꯃꯔꯝ ꯑꯗꯨꯅ ꯑꯣꯒꯁ꯭ꯠ 20 "
        "ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔꯤ ꯂꯣꯟꯒꯤ ꯅꯨꯃꯤꯠ ꯑꯣꯏꯅ ꯄꯥꯡꯊꯣꯛꯏ꯫",
    "The Sangai is a rare brow-antlered deer found only in Manipur. It is the state animal of Manipur and lives in Keibul Lamjao National Park.":
        "ꯁꯪꯒꯥꯏ ꯑꯁꯤ ꯃꯅꯤꯄꯨꯔ ꯈꯛꯇꯗ ꯐꯪꯕ ꯌꯥꯝꯅ ꯇꯥꯡꯕ ꯁꯖꯤ ꯃꯈꯜ ꯑꯃꯅꯤ꯫ ꯃꯁꯤ ꯃꯅꯤꯄꯨꯔꯒꯤ ꯔꯥꯖ꯭ꯌꯒꯤ ꯁꯥ ꯑꯣꯏ ꯑꯃꯁꯨꯡ "
        "ꯀꯩꯕꯨꯜ ꯂꯝꯖꯥꯎ ꯅꯦꯁꯅꯦꯜ ꯄꯥꯔꯛꯇ ꯂꯩ꯫",
}

# IndicTrans2 spellings -> the spellings used on Manipuri Wikipedia (applied to every translated text)
_MAYEK = "\uABC0-\uABFF"
FIXES = [
    (r"पाउखुम", "ꯄꯥꯎꯈꯨꯝ"),
    (r"ꯑꯦ\. ?ꯑꯥꯏ\.?(?=[\s꯫,?!]|$)", "ꯑꯦ.ꯑꯥꯏ."),
    (r"ꯑꯦ\. ?ꯑꯥꯏ\.?(?=[" + _MAYEK + "])", "ꯑꯦ.ꯑꯥꯏ."),
    (r"\.\.", "."),
    (r"ꯑꯦꯁ꯭ꯇꯦꯟ꯭ꯇ|ꯑꯦꯁꯦꯁ꯭ꯇꯦꯟ꯭ꯇ|ꯑꯦꯁꯤꯁ꯭ꯇꯦꯟ꯭ꯇ", "ꯇꯦꯡꯕꯥꯡꯂꯣꯏ"),
    (r"ꯃ(?:ꯦꯏ|ꯥꯏ)ꯇ(?:ꯤ|ꯦ)ꯂꯣꯟ", "ꯃꯤꯇꯩꯂꯣꯟ"),
    (r"ꯃ(?:ꯦꯏ|ꯦ|ꯤ)ꯇ(?:ꯦꯏ|ꯦ|ꯩ) ?ꯃꯌꯦꯛ|ꯃꯤꯠꯏ ꯃꯌꯦꯛ", "ꯃꯤꯇꯩ ꯃꯌꯦꯛ"),
    (r"ꯃꯦꯏꯇꯦꯏ|ꯃꯦꯏꯇꯦ|ꯃꯦꯇꯦꯏ", "ꯃꯤꯇꯩ"),
    (r"ꯆꯤꯡꯈ(?:ꯤꯡ|ꯤꯟ|ꯩ|ꯦꯏ|ꯦꯡ)(?:ꯒ|ꯉ)ꯥꯟꯕꯥ?", "ꯆꯤꯡꯈꯩꯉꯥꯟꯕ"),
    (r"ꯃꯟꯄꯨꯔꯤ|ꯃ꯭ꯌꯨꯅꯤꯄꯨꯔꯤ", "ꯃꯅꯤꯄꯨꯔꯤ"),
    (r"ꯃꯟꯄꯨꯔ", "ꯃꯅꯤꯄꯨꯔ"),
    (r"ꯏꯝꯐꯣꯜ|ꯏꯝꯐꯜ(?!ꯂ)", "ꯏꯝꯐꯥꯜ"),
    (r"ꯂꯣꯛꯇꯛ ꯂꯦꯛ", "ꯂꯣꯛꯇꯥꯛ ꯄꯥꯠ"),
    (r"ꯂꯣꯛꯇꯛ", "ꯂꯣꯛꯇꯥꯛ"),
    (r"ꯁꯡꯒꯥꯏ", "ꯁꯪꯒꯥꯏ"),
    (r"ꯁꯥꯒꯣꯜ ꯀꯥꯡꯖꯦꯏ", "ꯁꯒꯣꯜ ꯀꯥꯡꯖꯩ"),
    (r"ꯀꯡ꯭ꯒꯂꯥ|ꯀꯥꯡꯒꯂꯥ", "ꯀꯥꯡꯂꯥ"),
    (r"ꯀꯡ꯭ꯒꯂꯤꯄꯥꯛ", "ꯀꯪꯂꯩꯄꯥꯛ"),
    (r"ꯀꯦꯕꯨꯜ|ꯀꯥꯏꯕꯨꯜ", "ꯀꯩꯕꯨꯜ"),
    (r"ꯏꯃꯥ ꯀꯦꯊꯦꯜ", "ꯏꯃꯥ ꯀꯩꯊꯦꯜ"),
    (r"ꯆꯦꯔꯥꯎꯕꯥ", "ꯆꯩꯔꯥꯎꯕ"),
    (r"ꯅꯤꯡꯒꯣꯜ ꯆꯛꯀꯧꯕꯥ", "ꯅꯤꯉꯣꯜ ꯆꯥꯛꯀꯧꯕ"),
    (r"ꯍꯤꯌꯥꯡꯒꯥꯏ", "ꯍꯤꯌꯥꯡꯒꯩ"),
    (r"ꯐꯨꯃꯤꯗꯤ", "ꯐꯨꯝꯗꯤ"),
    (r"ꯅꯣꯡꯒꯥꯏꯟ", "ꯅꯣꯡꯌꯤꯟ"),
    (r"ꯂꯥꯏ ꯍꯔꯥꯎꯕꯥ", "ꯂꯥꯏ ꯍꯔꯥꯎꯕ"),
    (r"ꯌꯥꯑꯣꯁꯥꯡ", "ꯌꯥꯎꯁꯪ"),
    (r"ꯊꯥꯕꯜ ꯆꯣꯡꯕꯥ", "ꯊꯥꯕꯜ ꯆꯣꯡꯕ"),
    (r"ꯊꯣꯡꯖꯣꯝ", "ꯈꯣꯡꯖꯣꯝ"),
    (r"ꯅꯨꯄꯤ ꯂꯦꯟ", "ꯅꯨꯄꯤ ꯂꯥꯟ"),
    (r"ꯆꯛ-ꯍꯥꯎ", "ꯆꯥꯛꯍꯥꯎ"),
    (r"ꯐꯥꯅꯦꯛ", "ꯐꯅꯦꯛ"),
    (r"ꯂꯥꯏ ꯂꯦꯅꯤꯡꯊꯧ", "ꯂꯥꯏꯅꯤꯡꯊꯧ"),
    (r"ꯁꯅꯥꯃꯥꯍꯤ", "ꯁꯅꯥꯃꯍꯤ"),
    (r"ꯊꯣꯕꯜ", "ꯊꯧꯕꯥꯜ"),
    (r"ꯅꯥꯒꯥꯂꯦꯟ(?![ꯗ꯭])", "ꯅꯥꯒꯥꯂꯦꯟꯗ"),
    (r"(?<![" + _MAYEK + r"])ꯑꯁꯝ(?=[ꯒꯅꯗ\s꯫,]|$)", "ꯑꯁꯥꯝ"),
    (r"ꯔꯥꯖ꯭ꯌꯒꯤ ꯁꯥꯅꯤ", "ꯔꯥꯖ꯭ꯌꯒꯤ ꯁꯥ"),
    (r"आकꯁꯥ|ꯑꯥꯀꯥꯁꯕꯥꯟ|ꯑꯥꯀꯥꯁꯕꯥ", "ꯑꯇꯤꯌꯥ"),          # Hindi 'akash' for the sky
    (r"ꯁꯪꯒꯥꯏ ꯖꯤ[ꯔꯟ]", "ꯁꯪꯒꯥꯏ ꯁꯖꯤ"),                  # deer
    (r"['\"]", ""),
    (r" {2,}", " "),
]
_FIXES = [(re.compile(a), b) for a, b in FIXES]
_OTHER_INDIC = re.compile(r"[\u0900-\u097F\u0980-\u09FF]")


def fix_mni(text: str) -> str:
    for pat, rep in _FIXES:
        text = pat.sub(rep, text)
    return text.strip()


# IndicTrans2 writes the "No" that opens an answer as ꯅꯠꯇ꯭ꯔꯒ ("or") or ꯂꯩꯇꯦ ("there is not"): 82 of the 83
# chat_mni answers that open with "No," and four of the seed's five. ꯅꯠꯇꯦ is "no".
_NO_EN = re.compile(r"No[,.!](\s|$)")
_NO_MNI = re.compile(r"(ꯅꯠꯇ꯭ꯔꯒ|ꯂꯩꯇꯦ)(?=[,꯫!\s]|$)")


def fix_no(en: str, mni: str) -> str:
    """The Mayek of a turn whose English opens with "No," (or "No." or "No!"), opening with ꯅꯠꯇꯦ (no)."""
    m = _NO_MNI.match(mni) if _NO_EN.match(en.strip()) else None
    return "ꯅꯠꯇꯦ" + mni[m.end():] if m else mni


def has_other_script(text: str) -> bool:
    """Devanagari or Bengali letters left in a Mayek translation (IndicTrans2 sometimes leaks them)."""
    return bool(_OTHER_INDIC.search(text))


def english_strings() -> list[str]:
    out = set()
    for _, groups in SETS:
        for qs, ans in groups:
            out.update(qs)
            out.update(ans)
    for d in DIALOGS:
        for u, a in d:
            for t in (u, a):
                out.add(t.replace("{NAME}", DIALOG_NAME).replace("{PLACE}", DIALOG_PLACE))
    return sorted(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strings", required=True, help="write the English strings to translate (JSON list)")
    a = ap.parse_args()
    json.dump(english_strings(), open(a.strings, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
