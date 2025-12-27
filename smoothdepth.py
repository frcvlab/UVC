# Two images are used to generate stereo dept
# this is then rotated
# and used to generate an image from a new viewpoint
#
import cv2
import numpy as np
import math
import pyrealsense2 as rs

# does blurring help fill holes etc, 
#depthSb = cv2.blur(depthS,(5,5))
# blurring at 3,3 and 101, are no good

#cv2 has a depth cleaner invented for the kinect, will it work here?
#dc=cv2.rgbd.DepthCleaner_create(cv2.CV_16U,7,cv2.rgbd.DepthCleaner_DEPTH_CLEANER_NIL)
#depthSb=dc.apply(depthS)
# no it doesn't work

#the realsense library has a bunch of depth filters - do they help
#depthSa=np.asanyarray(dp)
#decimation=rs.decimation_filter()
#depthSb=decimation.process(depthSa)
# only operates on frames and no conversion from cv2 to frames




# smooth the depth in points, return smoothed points and depth image
def smooth_depth(depth):
  #depthS = cv2.convertScaleAbs(depth)
  #return None,im,im
  #
  cheight,cwidth=depth.shape
  #
  #depth=np.full((cheight,cwidth),65535,np.uint16)
  #depthS=np.full((cheight,cwidth),65535,np.uint16)
  depthSa=np.full((cheight,cwidth),65535,np.uint16)

  #make a depth image
  #i=0
  #for u in range(cheight):
  # for v in range (cwidth):
  #   depth[u,v]=points[i]
  #   i+=1

  #normalize the 16bit ranges for viewing
  #cv2.normalize(depth,dst=depthS,alpha=0,beta=65535,norm_type=cv2.NORM_MINMAX)
  depthS=cv2.medianBlur(depth,3)
  #cv2.normalize(depth,dst=depthSa,alpha=0,beta=65535,norm_type=cv2.NORM_MINMAX)

  #return None,depthS,depthSa

  #fill holes
  mx = depthS.max()
  mn = depthS.min()
  for u in range(cheight):
    for v in range(cwidth):
      if depthS[u,v]<int(mn+250):
        depthSa[u,v]=int(mx*0.85)

  return None,depthSa,depthS

  #blur the image
  for i in range(5):
    depthSb=cv2.medianBlur(depthSa,5)
    depthSa = depthSb
  return None,depthSa,depthSa
  #close up holes
  kernel = np.ones((5,5), np.uint8)
  depthSb = cv2.morphologyEx(depthSa, cv2.MORPH_CLOSE, kernel, iterations=5)

  #make a new poiunts list from image
  i=0
  npoints=np.zeros( (1,3), np.uint16)
  #for u in range(cheight):
  # for v in range (cwidth):
  #    npoints[i]=depthSb[u,v]
  #    i+=1
     
  return npoints, depthSb, depthS

if __name__ == "__main__":
  # Read images
  filename='trees022625'
  rgb = cv2.imread(filename+'.jpg')
  #depth = cv2.imread(filename+'.png')
  points=np.loadtxt(filename+'.txt')
  cheight,cwidth,cchannels=rgb.shape

  print("points.shape ",points.shape)
  print("rgb image size ", cheight,cwidth,cchannels)


  npoints,depthSb,depthS = smooth_depth(points,cheight,cwidth)

  print("going into dsplay")

  cv2.namedWindow("Depth",cv2.WINDOW_KEEPRATIO)
  cv2.namedWindow("Depth Processed",cv2.WINDOW_KEEPRATIO)
  cv2.imshow("Depth",depthS)
  cv2.imshow("Depth Processed",depthSb)
  cv2.waitKey(0)
  cv2.destroyAllWindows()
