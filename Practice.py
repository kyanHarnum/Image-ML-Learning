import numpy
import cv2
import os
import time
from itertools import islice
import pandas as pd
import pytorch


#Best image size for detection is 224x224

image_directory = r"D:\ML Practice\140k-real-and-fake-faces\real_vs_fake\real-vs-fake\test\fake"

'''
#-----------------------------Loads the directory and every individual photo from the directory---------------------------
for e in os.scandir(image_directory):
    cv2.imread(e)

    if e is None:
        print("no image")
    else:
        print("success: " + e.name)
#--------------------------------------------------------------------------------------------------------------------------
'''
'''
#-------------------------------Prints the photo in a small window---------------------------------------------
for e in islice(os.scandir(image_directory), 5):
    width = 300
    height = 300

    image = cv2.imread(e.path)

    resized_image = cv2.resize(image, (width, height))

    cv2.imshow("test", resized_image)
    cv2.waitKey(5000)
    

cv2.destroyAllWindows()
#--------------------------------------------------------------------------------------------------------------

'''

#Fake image dataset, 0 = real, 1 = fake
