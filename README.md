# cogs18-final-wta-prototype

* AS OF 12/01 - last function is added, but am going to add more comments + docs soon to guide through the mess) 
(But this is basically the blurb I wanted to put on my requirements.txt, just assume that it's all done as you read this)

In neuroscience, lateral inhibition and feature specialization are processes that are essentially the backbone for sensory processing in non-computer brains. Using math and computation, we can simulate these complex biological processes through competitive neural networks. So that is what I decided to do. 

Since the main goal of the final project is to "plan and write some code that solves a novel problem, one for which the solution is not pre-specified", the problem that my code is attempting to solve is to qualitatively define different neural network regimes based off the quantitative results of their simulations and to write some code that will place the results in a more digestible format and verify the results. To do this, I first simulated 5 neurons (making a circuit) following 5 different regimes: winner-takes-all, loser-takes-all, multi-active, and inactive. Then, I wrote functions to classify and then format the results, respectively. 

The requirements are to have at least three functions. Here are mine: 
- simulate_circuit()
- classify_circuit()
- format_summary()
- test_simulation_circuit() (found in test_function.py exclusively)

I imported a few packages to complete this: 
- dataclasses
- statistics
- numpy

* All import statements are included at the top of each code file they are relevant to.

The creations and syntax of the functions themselves, the loops, asserts, unique variable types, and nested conditionals are all things we learned in class. There are various comments and docs throughout the main simulation file particularly to guide through my work and go a bit more in depth on what I'm trying to accomplish. The main equation used is a very simplified recurrent inhibition equation, which I derived from this link to a document on neural dynamics: 

https://www.mcgill.ca/mathematical-physiology-lab/files/mathematical-physiology-lab/1984_mcm_uheiden_dynamics_recurrent_inhibition.pdf 

The equations in this document are all parts and pieces (and way more complicated versions) of the differential equation used in my project, but the document ends up showing the way less painful version of what they're talking about as a theorem, which is what I used in my project, but I changed the variables to some more common neuroscience-specific ones.

Honestly, this was my first time working directly with these hefty differential equations to make neural networks. In the past, I had just made simple neural networks and bots formed solely based on probability statistics and data for fun, so this was a unique challenge to build a simulation from the ground up. I really enjoyed it :-) I have almost 7 years of programming experience, 4 of which have been with Python (but I took a small break to focus a bit more on UX and web design so I was a bit rusty), so being able to do something that stretched my brain a bit and challenged me was really fun. 
This project taught and reminded me just how critical it is to organize and outline your code ahead of time and to keep all your variable names and functions straight. Sometimes I found myself getting lost in all the syntax and indentation and losing a little bit of track on where exactly I had put certain loops or conditionals or declared certain variables, so I learned to be more careful and to note it down while coding moving forward. Outlining definitely helps. 

** A small note: I coded all of this in VSCode (which also supports Jupiter!), and then transferred it to our Datahub. There's definitely some overlap with the test functions and the actual simulation itself, but I wanted to showcase the program actually crunching the numbers and verifying the math to come up with the right solution. Because it's cool.

Anywaaaays hope you enjoy! It's a silly thing but I've honestly been wanting to work on this stuff for a while and this class allowing us to choose a project gave me the motivation to actually try it. :3 

Byebye~
- Mia
