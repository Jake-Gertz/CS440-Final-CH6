"""
binary2image.py - Step 1 of the CNN pipeline (book Section 6.3.1).

Turns every program file (binary) into a grayscale PNG "malware image":
    1. Read the file as raw bytes. Each byte is a number from 0 to 255.
    2. Treat each byte as one gray pixel (0 = black, 255 = white).
    3. Lay the pixels out row by row into a 2D image. The row width depends
       on the file size (the get_size table from Nataraj et al.).

Run it from the code folder:
    python binary2image.py
Input:  data/binary/Benign/*  and  data/binary/Virus/*   (Virus = all malware)
Output: data/L/Benign/*_L.png and data/L/Virus/*_L.png   ("L" = grayscale in PIL)
"""
import os
from PIL import Image
from queue import Queue
from threading import Thread
import glob
import config
import numpy as np


def getBinaryData(filename):
	"""
	Extract byte values from binary executable file
	:param filename: executable file name
	:return: numpy array of byte values (each one 0 to 255)
	"""
	# CHANGED: the original read the file one byte at a time in a Python loop,
	# which is very slow for multi-megabyte programs. np.fromfile reads the
	# whole file at once and gives the exact same byte values.
	return np.fromfile(filename, dtype=np.uint8)


def createGreyScaleImage(filename, width=64):
	"""
	Create greyscale image from binary data. Use given with if defined or create square size image from binary data.
	:param filename: image filename
	"""
	greyscale_data  = getBinaryData(filename)
	size            = get_size(len(greyscale_data), width)
	save_file(filename, greyscale_data, size)


def image_path_for(filename, image_type='L'):
	"""Where the image for a given binary is saved, e.g.
	data/binary/Virus/abc123 -> data/L/Virus/abc123_L.png"""
	name = os.path.basename(os.path.splitext(filename)[0])
	# The label comes from the folder name, same rule as the original code.
	label_folder = 'Virus' if filename.find('Virus') != -1 else 'Benign'
	# CHANGED: the original saved to "images/...", but detection.py reads
	# from "data/L/...". Now both use config.data_dir so they always match.
	return os.path.join(config.data_dir, label_folder, name + '_' + image_type + '.png')


def save_file(filename, data, size):

	try:
		# Pad the byte array with zeros (black pixels) so it exactly
		# fills width * height, then reshape it into rows.
		# This gives the same picture as the original putdata() call,
		# but works directly on the fast numpy array.
		width, height = size
		pixels = np.zeros(width * height, dtype=np.uint8)
		pixels[:len(data)] = data
		image = Image.fromarray(pixels.reshape(height, width), mode='L')

		imagename = image_path_for(filename, 'L')
		os.makedirs(os.path.dirname(imagename), exist_ok=True)
		image.save(imagename)
	except Exception as err:
		# CHANGED: the original called pdb.set_trace() here, which pauses the
		# program and waits for a person to type into the debugger. Inside the
		# background threads that just freezes everything. Now we print the
		# error and move on to the next file.
		print('Could not convert', filename, ':', err)


def get_size(data_length, width=64):
	# source Malware images: visualization and automatic classification by L. Nataraj
	# url : http://dl.acm.org/citation.cfm?id=2016908

	if width is None: # with don't specified any with value

		size = data_length

		if (size < 10240):
			width = 32
		elif (10240 <= size <= 10240 * 3):
			width = 64
		elif (10240 * 3 <= size <= 10240 * 6):
			width = 128
		elif (10240 * 6 <= size <= 10240 * 10):
			width = 256
		elif (10240 * 10 <= size <= 10240 * 20):
			width = 384
		elif (10240 * 20 <= size <= 10240 * 50):
			width = 512
		elif (10240 * 50 <= size <= 10240 * 100):
			width = 768
		else:
			width = 1024

		height = int(size / width) + 1

	else:
		height = width
		width  = int(data_length / width) + 1
	return (width, height)


def run(file_queue, width):
	# Each worker thread keeps taking file names off the shared queue
	# until the queue is empty.
	while not file_queue.empty():
		filename = file_queue.get()
		# Skip files that were already converted, so the script can be
		# stopped and restarted without redoing work.
		if not os.path.exists(image_path_for(filename, 'L')):
			createGreyScaleImage(filename, width)
		if file_queue.qsize() % 100 == 0:
			print(file_queue.qsize(), 'files left to convert')
		file_queue.task_done()


def main(width=None, thread_number=7):
	# Get all executable files in input directory and add them into queue
	# CHANGED: the original built this list from data/CFG_hex/, which only
	# exists after running the angr CFG extractor (binary2cfg.py, the GNN's
	# preprocessing step). That made the CNN depend on the GNN pipeline and
	# silently dropped any file angr could not parse. We now read the binaries
	# directly from data/binary/.
	files = glob.glob("data/binary/Benign/*") + glob.glob("data/binary/Virus/*")
	print(len(files), 'binaries found')
	file_queue = Queue()
	for f in files:
		file_queue.put(f)
	for index in range(thread_number):
		thread = Thread(target=run, args=(file_queue, width))
		thread.daemon = True
		thread.start()
	file_queue.join()
	print('Done. Images are in', config.data_dir)


if __name__ == '__main__':
    # width=None means "pick the row width from the file size table" in get_size().
    main(width=None)

