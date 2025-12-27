
#
# DarkYoloLib
# Interface to the darknet Yolo system
# dml Nov 2021
#
# modified to add list of 'reject' classes and scales
# to handle wavn


import argparse
import os
import glob
import random
import time
import cv2
import numpy as np
import sys

sys.path.insert(0,"/home/labaccount/ROS/darknet/")

import darknet


class darkYolo:

   #./darknet detect cfg/yolov3-openimages.cfg yolov3-openimages.weights -thresh 0.2


    def __init__(self,showFlag=False):
        self.path = '/home/labaccount/ROS/darknet/'
        self.config_file = self.path+"./cfg/yolov3-openimages.cfg" #"./cfg/yolov4.cfg"
        self.data_file=self.path+"./cfg/openimages.data"#"./cfg/coco.data"
        self.weights=self.path+"./yolov3-openimages.weights" # ./yolov4.weights"
        self.thresh=0.01
        self.showFlag=showFlag
        self.rejectScale=0.9 #0.45
        self.rejectClasses=[]
        print("Darknet startup th={:.2f} rsc={:.2f} rcl={}".format(self.thresh,self.rejectScale,self.rejectClasses))
        random.seed(3)  # deterministic bbox colors
        self.network, self.class_names, self.class_colors = darknet.load_network(
            self.config_file,
            self.data_file,
            self.weights,
            batch_size=1
        )
        self.width = darknet.network_width(self.network)
        self.height = darknet.network_height(self.network)
        self.darknet_image = darknet.make_image(self.width, self.height, 3)
        self.fpsctr=0
        print("                 ..done.")
        self.image_name_hard = self.path+"./data/urban1.jpg" #input("Enter Image Path: ")
        return

    def image_detection(self,image, network, class_names, class_colors, thresh, darknet_image,height,width):
        # Darknet doesn't accept numpy images.
        # Create one with image we reuse for each detect
        #width = darknet.network_width(network)
        #height = darknet.network_height(network)
        #darknet_image = darknet.make_image(width, height, 3)

        #image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_resized = cv2.resize(image_rgb, (width, height),
                                   interpolation=cv2.INTER_LINEAR)

        darknet.copy_image_from_bytes(darknet_image, image_resized.tobytes())
        detections = darknet.detect_image(network, class_names, darknet_image, thresh=thresh)
        #darknet.free_image(darknet_image)
        image = darknet.draw_boxes(detections, image_resized, class_colors)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB),detections

    def convert2relative(self, image, bbox):
        """
        YOLO format use relative coordinates for annotation
        """
        x, y, w, h = bbox
        height, width, _ = image.shape
        return x/width, y/height, w/width, h/height
        
    def topDetection(self,n):
        # returns top detection element
        #print("topDetection: starts with ",len(self.detections)," detections.")
        #step 1: filter models you don't want to see 
        unuseful=self.rejectClasses # model I really don't want to see
        newlist=[]
        ims = self.iw*self.ih
        print(" Yolo filter rejects: t=",self.thresh)
        for obj in self.detections:
            bb=obj[2]
            #remove any object that is too big
            scale = (bb[2]-bb[0])*(bb[3]-bb[1]) / ims
            if (not obj[0] in unuseful) and scale<self.rejectScale and obj[1]>=100*self.thresh:
                #obj[1]=0.0 # set low probability
                #print("appending ",obj[1],self.thresh,obj[1]>=self.thresh)
                newlist.append(obj)
            else:
                if ( obj[0] in unuseful):
                    continue#print(obj[0]," reject unuseful")
                elif scale>=self.rejectScale:
                    print("        ",obj[0]," reject scale ",scale)
                elif obj[1]<100*self.thresh:
                    print("        ",obj[0]," reject thresh ",obj[1])
                #print("too big, not useful, unlikely ",obj,end=" ")
            #print(obj)
        print("        --------        ")
        self.detections=newlist
        #print("topDetection: Filter1: left with ",len(self.detections)," detections.")
        #print(self.detections)
        
        #step 2: now sort them  
        self.detections.sort(reverse=True,key=lambda d: float(d[1]))
        if len(self.detections)<n:
           n = len(self.detections)
        
        toplist = []
        # step 3: filter duplicates 
        for obj in self.detections:
            found=False
            for t in toplist:
                if t[2] ==obj[2]:
                    found=True
                    #print("duplicate ",obj)
                    break
            if not found:
                toplist.append(obj)
        self.detections = toplist
        #print("topDetection: Filter2: left with ",len(self.detections)," detections.")
        return toplist[0:n]


    def doYolo(self,image,doBlur=True):
        if image is None:
            image = image = cv2.imread(self.image_name_hard)
        if doBlur:
            imageb=cv2.blur(image,(7,7)) # blur the input image a little, to help graphical input
            image=imageb
            #print("Blurred Yolo.")
        prev_time = time.time()
        newimage, self.detections = self.image_detection(
            image, self.network, self.class_names, self.class_colors, 0.01, self.darknet_image, self.height, self.width
            )
        #darknet.print_detections(detections, args.ext_output)
        
        # convert detections to numbers and diagonal of BB
        newdetections=[]
        self.iw, self.ih = image.shape[1], image.shape[0]
        dw,dh =self.iw/self.height, self.ih/self.width
        for det in self.detections:
            newdet = [ det[0] , float(det[1]) ] # start with name and confidence
            fbb= [ float(b) for b in det[2] ]
            # yolo bb are centered with +/- w,h/2
            l = max(0,int((fbb[0] - fbb[2] / 2) * dw))
            r = min(image.shape[1],int((fbb[0] + fbb[2] / 2) * dw))
            t = max(0,int((fbb[1] - fbb[3] / 2) * dh))
            b = min(image.shape[0],int((fbb[1] + fbb[3] / 2) * dh))
            newdet.append( [ l, t, r, b ] )
            newdetections.append(newdet)
        self.detections = newdetections # replace the list
        fps = (1.0/(time.time() - prev_time))
        self.fpsctr += 1
        if self.fpsctr>1000000:
            self.fpsctr=0
            print("FPS: {}".format(fps))
        #print("predictions ",self.detections)
        if self.showFlag:
            for newdet in newdetections:
                det=newdet[2] 
                print(newdet)
                cv2.rectangle(image,(det[0],det[1]),(det[2],det[3]),(255,0,0),1)
            cv2.imshow('Detections', newimage)
            cv2.waitKey(0)
        return self.detections


