# Supplemental Data. Wenke et al. (2011) Plant Cell 10.1105/tpc.111.088682.

# Supplemental Dataset 1. Python script of the SINE-Finder.

# sine_finder

# meta

__program_name__ = "sine_finder.py"
__version_no__ = "1.0.1"
__version_date__ = "2010-09-28"


#################
# CONFIGURATION #
#################

# Default values for commandline options

options = {
	'verbose': 0,
	'RUNTYPE': 'chunkwise',                 # possible: 'seqwise'
	'TSD_MISMATCH_TOLERANCE': 2,
	'TSD_MIN_WORDSIZE': 5,
	'TSD_MISMATCH_PENALTY': 1,
	'TSD_SCORE_CUTOFF': 10,
	'TSD_ORIENTATION': 'FR',                # possible: 'F', 'R', 'FR'
	                                        # 'R' equal to 'F' but as 
	                                        # a result of reverse search  
	'CHUNKSIZE': 10000,
	'OVERLAP': 1000,
	'OUTTYPE': 'fasta',
	}
EXITCHAR = "qQ"

# File extensions shown in the "file browser"

extensions = ('fas','fasta','mfa',)


###########
# IMPORTS #
###########

import argparse, base64, bisect, json, string, re, os, sys, time
from functools import reduce


###############################
# CONSTANTS, GLOBAL VARIABLES #
###############################

# Detailed description of command line arguments

__description__ = """
  sine_finder [options] <fastafile_name>

  use -h for a detailed description of command line arguments

  DESCRIPTION:

      sine_finder.py is a script for the analysis of sequence 
      files for putative members of the SINE repeat family.

      The program is written in Python (http://www.python.org/).
      Besides an installation of Python (at least version 2.5)
      there are no other requirements. The script contains a
      basic MotifFinder class, which performs a pattern search
      by regular expressions. A derived SINEFinder class
      extends the functionality to examine TSDs (target site
      duplications). Search patterns can easily be modified.

      The sine_finder may be used in 3 ways:
         - command line mode by calling with arguments
         - interactive mode by calling without arguments
         - as a module by including it in other scripts

      Sequences to be analysed should be in FASTA format: 
         - a record starts with an ID line having '>' as 
           first character,
         - descriptive data may follow the ID delimited 
           by spaces,
         - sequence might be wrapped and displayed over 
           several lines,
         - multiple sequence entries are allowed,
         - empty lines between records are allowed.
      For datasets with very long sequences the option 'chunk-
      wise' may be used. Then at once sequences are only 
      read and processed in segments of a specified length 
      (chunks). To avoid loss of matches at split sites chunks
      can overlap (size of overlap is definable, duplicate
      matches are removed).

  STRATEGY

      The script performs a search in two steps: 

         1. A pattern search. The pattern is defined as a 
            regular expression, which is a textual description
            for a set of strings. It consists of groups or
            subpatterns so that the result contains the
            sequence matches for these as well. 

            As example: the a-box pattern '[GA][CGA]TGG'
            may result in ACTGG or GATGG whereas a spacer
            pattern like '.{25,50}' matches any sequence as
            long as it has a length between 25 and 50 bp.

         2. A TSD cannot be found with a regular expression, 
            so in the pattern search regions have to be defined
            where the TSDs are expected. In a second step these 
            matches were examined for TSDs.

            Each result of the pattern search produces two
            TSD expectation regions which are compared by a fuzzy
            matching. Doing this a window of the size of MIN_WORDSIZE 
            shifts over sequence 1 and a search for exact 
            counterparts of these 'words' in sequence 2 is
            performed. Matches and their coordinates are 
            returned. These serve as seed for the following
            procedure where the given matches are extended to the 
            right and to the left until MISMATCH_TOLERANCE is reached.
            Terminal mismatches are clipped.

      (For additional information on regular expressions 
      and their syntax: http://docs.python.org/library/re.html)
"""

__usage__ = """
  sine_finder [options] <fastafile_name>

  OPTIONS:

     -h     (help:) display this message.
     -d     (description:) display a short description of the 
            program.
     -v     (version:) print version number.

     EVALUATION PARAMETERS:

     -T (seqwise|chunkwise)
            (run type:) the way how infiles are processed (default:
            %(RUNTYPE)s).

            'seqwise': each sequence is loaded and searched for patterns.
               For large sequences 'chunkwise' is the better choice.
            'chunkwise': only fragments (chunks) of the sequence are
               loaded and processed. The size is defined by option
               -C. To ensure that matches do not get lost by sequence 
               splitting an overlap should be specified (option -O).

     -t <integer>
            TSD mismatch tolerance (default:%(TSD_MISMATCH_TOLERANCE)s).

     -w <integer>
            word size TSD seed starts search with (default:%(TSD_MIN_WORDSIZE)s).

     -p <integer>
            penalty for a nucleotide mismatch in TSD search (default:
            %(TSD_MISMATCH_PENALTY)s).

     -s <integer>
            TSD score cutoff (default:%(TSD_SCORE_CUTOFF)s).

     -o (F|R|FR) 
            direction of TSD search, allowed orientation (default:%(TSD_ORIENTATION)s).

     (only chunkwise processing:)

     -C <integer>
            (chunksize:) size of each fragment loaded and processed
            individually. Use only when -T is set to chunkwise (default: 
            %(CHUNKSIZE)s).

     -O <integer>
            (overlap:) overlap of fragments treated by chunkwise processing.
            Use only when -T is set to chunkwise (default:%(OVERLAP)s).

     OTHER OPTIONS:

     -f (fasta|csv|both)
           (file type:) file type result is written to (default:%(OUTTYPE)s).

     -V    (verbose:) display program call.

"""

# String formats for version and error messages

__version__ = "\nVERSION: %s (%s)\n\n"
__error_msg__ = "\nERROR %02d: %s\n"

# Messages for defined errors

__errorcodes__ = {
	0: "unrecognized error",
	1: "'%s' is not a file",
	2: "wrong or missing option for '%s'",
	3: "'%s' seems to be no fasta file",
	12: "during blast",
	13: "two filenames required",
	51: "argument for '%s' must be %s",
	53: "overlap should be smaller than chunk size",
	100: "not yet supported"
	}


#############
# FUNCTIONS #
#############

def exit_on_error(number, *args):
	"""Output on error."""

	sys.stderr.write("sine_finder_version=%s\n" % __version_no__)
	if args:
		error_txt = __errorcodes__[number] % tuple(args)
	else:
		error_txt = __errorcodes__[number]
	sys.stderr.write(__error_msg__ % (number, error_txt))

	sys.exit()
	
def prompter(oname, **kwargs):
	"""
	For printing of a prompt under interactive mode.
	
	The function supports:
	   - check for required arguments
	   - validation of input
	   - selection of a set of options
	   - supplementation of options
	"""

	# Prompting for a valid input
	
	while 1:

		# Construction of a note for special information
		
		l = []
		if kwargs.setdefault('input_required', False) is True:
			l.append("input_required")
		if kwargs.setdefault('note', ''):
			l.append(kwargs['note'])
		if l:
			app = " (%s)" % ', '.join(l)
		else:
			app = ""

		# Prompt with options: display the set of options
		
		if kwargs.setdefault('options', []):
			print()
			for i in range(len(kwargs['options'])):
				if not kwargs['options'][i]:
					print()
				print("\t(% 3d) %s" % (i, kwargs['options'][i][1]))

		# The data input.
		# For to leave the program you should interrupt by CTRL+c!
		print()
		try:
			choice = input("%s%s: " % (oname, app))
			if choice and choice in EXITCHAR:
				#print "'%s'" % choice, "'%s'" % EXITCHAR 
				sys.exit("Bye!")
		except KeyboardInterrupt:
			choice = input("\nquit (q) OR continue (any input)? ")
			if choice == 'q':
				sys.exit("Bye!")
			continue
		if not choice and 'default' in kwargs:
			choice = kwargs['default']

		# Evaluation of chosen option
		
		if kwargs.setdefault('options', []):
			if kwargs.setdefault('allow_raw', False) is True and choice.startswith('='):
				choice = choice[1:]
			else:
				try:
					choice = kwargs['options'][int(choice)][0]
				except ValueError:
					continue
				except IndexError:
					continue

		if not kwargs.setdefault('validate', lambda v: True)(choice):
			continue

		# The while-loop will be left when the choice is accepted or no input is required.

		if choice or kwargs['input_required'] is False:
			return choice

# Lambda-functions

is_integer = lambda v: type(v) == int or re.match(r"^\d+$", v)
is_integer_argv = lambda o: re.match(r"^\d+$", sys.argv[sys.argv.index(o)+1])
is_float = lambda v: type(v) in (int, float) or re.match(r"^\d+\.?\d*$", v)
is_float_argv = lambda o: re.match(r"^\d+\.?\d*$", sys.argv[sys.argv.index(o)+1])
get_extension = lambda f: f.split('.')[-1]
filter_extension = lambda f: get_extension(f) in extensions
seems_to_be_fasta = lambda f: open(f).read(10).strip().startswith('>')

###########
# CLASSES #
###########

class FastaIterator:
	
	config = {
		'RUNTYPE': 'chunkwise',
		'CHUNKSIZE': 10000,
		'OVERLAP': 1000,
		}

	def __init__(self, filename, **kwargs):
		
		self.filename = filename
		self.fi = open(self.filename)
		for k in self.__class__.config:
			if k in kwargs:
				setattr(self, k, kwargs[k])
			else:
				setattr(self, k, self.__class__.config[k])
		self.id = ''
		self.seq = ''
		self.cache = ''
		self.startpos = 0
	
	def _remaining_data(self):
		
		remain_len = self.CHUNKSIZE - len(self.seq)
		if remain_len > 0:
			self.seq += re.sub(r"\s", "", self.fi.readline(remain_len))
			if self.CHUNKSIZE - len(self.seq) > 0:
				return True
		return False

	def _read_chunk(self):
		
		# id
		# - get first character of next line
		if self.cache:
			fchar = self.cache
			self.cache = ''
		else:
			while 1:
				fchar = self.fi.readline(1)
				if not fchar:
					return False # EOF, no new sequence
				if not fchar.strip():
					continue
				break
		# - check if a new entry starts
		if fchar == '>':
			# new entry -> empty vars
			id_line = self.fi.readline()
			self.id = id_line.strip().split()[0]
			self.seq = ''
			self.startpos = 0
		# sequence
		else:
			# continue with old entry ->
			# - use self.id
			# - put overlap in seq
			# - calculate pos with overlap
			self.startpos = self.startpos + self.CHUNKSIZE - self.OVERLAP
			self.seq = self.seq[-self.OVERLAP:] + fchar
			# add rest of the line
			if not self._remaining_data():
				# chunksize reached (overlap + 1 = chunksize!)
				return True
		# now read next lines until line starts with ">" or chunksize reached
		while 1:
			fchar = self.fi.readline(1)
			if not fchar:
				return True # EOF, evaluate sequence
			if not fchar.strip():
				continue
			if fchar == '>':
				# new entry -> put to cache
				# sequence entry can be evaluated
				self.cache = fchar
				return True
			else:
				self.seq += fchar
				if not self._remaining_data():
					# chunksize reached
					return True
	
	def _read_sequence(self):
		
		# id
		while 1:
			if self.cache:
				line = self.cache
				self.cache = ''
			else:
				line = self.fi.readline()
			if not line:
				return False # EOF, no new sequence
			elif not line.strip():
				continue
			m = re.match(r"^>(\S+)", line)
			if m:
				self.id = m.group(1)
				break
			else:
				raise Exception("file not in valid format")
		self.seq = ''
		# sequence
		while 1:
			line = self.fi.readline()
			if not line:
				return True # EOF, evaluate sequence
			if not line.strip():
				continue
			if line.startswith('>'):
				# new entry -> put to cache
				# sequence entry can be evaluated
				self.cache = line
				return True
			else:
				self.seq += re.sub(r"\s", "", line)
	
	def __next__(self):
		
		if self.RUNTYPE == 'seqwise':
			if self._read_sequence():
				return self.id, self.seq, self.startpos
		elif self.RUNTYPE == 'chunkwise':
			if self._read_chunk():
				return self.id, self.seq, self.startpos

	def close(self):
		
		self.fi.close()


class MotifFinder:
	"""
	Base class for motif finders.
	
	The sought-after motif can be divided into several 
	submotifs. The patterns (submotifs) can be defined
	as regular expressions and must be named each to 
	address them as group. Every segment between the
	submotifs must be defined as spacer: '.{minlen,maxlen}'.
	
	Patterns should be passed like this:
	   p = ((name1, pattern1), (name2, pattern2), ...)
	If you pass only one pattern a comma is required:
	   p = ((name1, pattern1),)
	
	Useage:
	    mf = MotifFinder()
	    mf.set_pattern(p)
	    mf.set_sequence(seq)
	    mf.search('FR')
	    => results are stored in mf.mm
	"""

	config = {
		'verbose': 0,
		}

	pattern = (("complete sequence", "^.*$"),)

	outformat = {
		'fasta': ">%(name)s %(direct)s %(start)s-%(end)s\n%(seq)s\n",
		'csv': "%(name)s\t%(direct)s\t%(start)s\t%(end)s\t%(seq)s\n",
		}
	prepend = {
		'fasta': "",
		'csv': "name\tdirect\tstart\tend\tsequence\n",
		}

	# Constructor of the class
	
	def __init__(self, **kwargs):

		# Configuration

		self.cfg = self.__class__.config.copy()
		for k in kwargs:
			if k in self.cfg:
				self.cfg[k] = kwargs[k]

		# Pattern

		self.set_pattern(self.__class__.pattern)

		# Variables

		self.seq = ''
		self.rseq = ''
		self.seqlen = 0
		self.mm = []
		self.status = 0
		self.header_written = False
	
	# PRIVATE METHODS

	def _construct_pattern(self, p):
		"""Concatenate the given re-patterns to one."""

		return reduce(lambda a, b: a + "(?P<%s>%s)" % (b[0], b[1]), p, "")

	def _revcomp(self, seq):
		"""Reverse-complement a sequence."""

		complstr = (
        	'GATCRYMKSWHBVDNXgatcrymkswhbvdnx-.',
        	'CTAGYRKMSWDVBHNXctagyrkmswdvbhnx-.'
        	)
		table = str.maketrans(*complstr)
		seq = seq.translate(table)
		return reduce(lambda a, b: b + a, seq, '')

	def _revcomp_m(self, coor1, coor2):
		"""Calculate coordinates on the reverted strand."""

		return (self.seqlen - coor2, self.seqlen - coor1)

	# PUBLIC METHODS

	def __len__(self):
		"""Amount of matches."""
	
		return len(self.mm)
	
	def set_pattern(self, p=[]):
		"""Definition of a search pattern and result groups."""

		if p:
			self.p = self._construct_pattern(p)
			self.groups = [v[0] for v in p]
		else:
			self.p = None
			self.groups = None


	def set_sequence(self, name='', seq='', offset=0):
		"""Setting of several attributes."""

		self.name = name
		self.seq = seq
		self.rseq = ''
		self.seqlen = len(seq)
		self.mm = []
		self.status = 0
		self.offset = offset

	#def findall(self, mm=[], offset=0, direct='F'):
	def findall(self, offset=0, direct='F'):
		"""
		Search all matches of the defined pattern and return their coordinates.
		This method 
		"""

		if direct == 'R':
			if not self.rseq:
				self.rseq = self._revcomp(self.seq)
		elif direct != 'F':
			raise ValueError("wrong argument for direction: '%s'" % direct)

		if direct == 'F':
			m = re.search(self.p, self.seq[offset:], re.I)
		elif direct == 'R':
			m = re.search(self.p, self.rseq[offset:], re.I)
		if m:
			start_coor = offset + m.start(1)
			end_coor = start_coor
			d = {
				'direct': direct, 
				'start': start_coor,
				}
			for g in self.groups:
				d["%s_start" % g] = offset + m.start(g)
				d["%s_end" % g] = offset + m.end(g)
				d["%s_seq" % g] = m.group(g)
				end_coor = max((end_coor, d["%s_end" % g]))
			d['end'] = end_coor
			if direct == 'F':
				d['seq'] = self.seq[start_coor:end_coor]
			elif direct == 'R':
				d['seq'] = self.rseq[start_coor:end_coor]
			offset = end_coor + 1
			self.mm.append(d)
			self.findall(offset, direct)
		self.status |= 1
	
	def search(self, direct='F'):
		"""A wrapper for the findall method, to perform search on both strands."""

		self.mm = []
		if 'F' in direct:
			if self.cfg['verbose'] == 1:
				print("   searching forward")
			self.findall(0, 'F')
		if 'R' in direct:
			if self.cfg['verbose'] == 1:
				print("   searching reverse")
			self.findall(0, 'R')

	def _prepare_matches_for_output(self, groups, formattype, as_motif):

		if not self.header_written:
			mm = [self.__class__.prepend[formattype]]
			self.header_written = True
		for m in self.mm:
			args = {} 
			if groups:
				if m['direct'] == 'F':
					seq = self.seq.lower()
				else:
					seq = self._revcomp(self.seq).lower()
				for g in groups:
					start, end = m['%s_start' % g], m['%s_end' % g]
					seq = seq[:start] + m['%s_seq' % g].upper() + seq[end:]
				args['seq'] = seq[m['start']:m['end']]
			else:
				args['seq'] = m['seq']
			args['direct'] = m['direct']
			if m['direct'] == 'F':
				args['start'] = m['start']+self.offset
				args['end'] = m['end']+self.offset
			else:
				args['start'] = (self.offset+self.seqlen)-m['end']
				args['end'] = (self.offset+self.seqlen)-m['start']
			args['name'] = "%s_%s-%s" % (self.name, args['start'], args['end'])
			mm.append(self.__class__.outformat[formattype] % args)
		return ''.join(mm)

	def matches_as_fasta(self, groups=[], as_motif=False):
		"""Output matches, coordinates and other data in FASTA format."""
		
		return self._prepare_matches_for_output(groups, 'fasta', as_motif)
	
	def matches_as_csv(self, groups=[], as_motif=False):
		"""Output matches, coordinates and other data in FASTA format."""
		
		return self._prepare_matches_for_output(groups, 'csv', as_motif)
	
	# DEBUGGING FUNCTIONS

	def show_matches(self, groups=[], wrap=100):
		"""
		Show matches aligned to the source sequence.
		You have to specify at least one group, otherwise
		nothing will be shown!
		
		TO DO:
		- one line for forward matches and one for reverse!
		- display as index not as character
		"""

		mm = [' '] * self.seqlen
		for m in self.mm:
			for g in groups:
				if m['direct'] == 'F':
					start, end = m['%s_start' % g], m['%s_end' % g]
				else:
					start, end = self._revcomp_m(m['%s_start' % g], m['%s_end' % g])
				mm[start:end] = (end - start) * [g[0]]
		out = []
		mm = ''.join(mm)
		for i in range(0, self.seqlen, wrap):
			out.append(("% 7d  % -"+str(wrap)+"s  % 7d\n") % (i+1+self.offset, self.seq[i:i+wrap], i+wrap+self.offset))
			out.append(("% 7d  % -"+str(wrap)+"s  % 7d\n") % (i+1+self.offset, mm[i:i+wrap], i+wrap+self.offset))
			out.append("\n")
		print("".join(out))

	def print_mm(self):
		"""Print data (strand, coordinates, sequence) of all matches."""

		for m in self.mm:
			print('direct', m['direct'])
			print('start', m['start']+self.offset)
			print('end', m['end']+self.offset)
			print('seq', m['seq'])
			for g in self.groups:
				for t in ('start', 'end', 'seq'):
					print("%s_%s" % (g, t), m["%s_%s" % (g, t)])
			print("-" * 20)


class SINEFinder(MotifFinder):

	config = {
		'verbose': 0,
		'TSD_MISMATCH_TOLERANCE': 2,
		'TSD_MIN_WORDSIZE': 5,
		'TSD_MISMATCH_PENALTY': 1,
		'TSD_SCORE_CUTOFF': 10,
		'TSD_ORIENTATION': 'F', # possible: 'FR'
		}

	pattern = (
		('TSD_region_1', ".{,40}"), 
		('a_box', "[GA][CGA]TGG"),
		('spacer_1', ".{25,50}"), 
		('b_box', "GTTC[AG]A"), 
		('spacer_2', ".{20,500}?"), 
		('polyA', "A{6,}|T{6,}"), 
		('TSD_region_2', ".{,40}"), 
		)

	outformat = {
		'fasta': ">%(name)s %(direct)s %(start)s:%(end)s TSD-len=%(length)s;TSD-score=%(score)s;TSD-mism=%(mm_count)s\n%(seq)s\n",
		'csv': "%(name)s\t%(direct)s\t%(start)s\t%(end)s\t%(length)s\t%(score)s\t%(mm_count)s\t%(seq)s\n",
		}
	prepend = {
		'fasta': "",
		'csv': "name\tdirect\tstart\tend\tTSD-len\tTSD-score\tTSD-mism\tsequence\n",
		}

	def __len__(self):
		"""Amount of matches with TSD-status True. Overrides method of base class."""
		
		if self.status & 2:
			return len([d for d in self.mm if d['TSD_status'] == True])
		else:
			return 0

	def evaluate_TSD(self):
		"""Extension of the base class. Evaluating TSD_regions for TSDs. Must be performed after findall-method."""

		for i in range(len(self.mm)):
			tsd = self.get_best_match(self.mm[i]['TSD_region_1_seq'], self.mm[i]['TSD_region_2_seq'])
			if tsd and tsd[3] >= self.cfg['TSD_SCORE_CUTOFF']:
				# TSD found
				start_coor = self.mm[i]['TSD_region_1_start'] + tsd[0][0]
				end_coor = self.mm[i]['TSD_region_2_start'] + tsd[1][1] + 1
				self.mm[i]['start'] = start_coor
				self.mm[i]['end'] = end_coor
				self.mm[i]['seq'] = self.seq[start_coor:end_coor]
				self.mm[i]['TSD_1_start'] = start_coor
				self.mm[i]['TSD_1_end'] = self.mm[i]['TSD_region_1_start'] + tsd[0][1] + 1
				self.mm[i]['TSD_2_start'] = self.mm[i]['TSD_region_2_start'] + tsd[1][0]
				self.mm[i]['TSD_2_end'] = end_coor
				self.mm[i]['TSD_score'] = tsd[3]
				self.mm[i]['TSD_mismatches'] = tsd[2]
				self.mm[i]['TSD_ORIENTATION'] = tsd[4]
				if self.mm[i]['direct'] == 'F':
					self.mm[i]['TSD_1_seq'] = self.seq[self.mm[i]['TSD_1_start']:self.mm[i]['TSD_1_end']]
					self.mm[i]['TSD_2_seq'] = self.seq[self.mm[i]['TSD_2_start']:self.mm[i]['TSD_2_end']]
				elif self.mm[i]['direct'] == 'R':
					if not self.rseq:
						self.rseq = self._revcomp(self.seq)
					self.mm[i]['TSD_1_seq'] = self.rseq[self.mm[i]['TSD_1_start']:self.mm[i]['TSD_1_end']]
					self.mm[i]['TSD_2_seq'] = self.rseq[self.mm[i]['TSD_2_start']:self.mm[i]['TSD_2_end']]
				self.mm[i]['TSD_status'] = True
			else:
				self.mm[i]['TSD_status'] = False
		self.status |= 2

	def _prepare_matches_for_output(self, groups, formattype, as_motif):

		mm = []
		if self.__class__.prepend[formattype] and not self.header_written:
			mm.append(self.__class__.prepend[formattype])
			self.header_written = True
		args = {'name': self.name} 
		for m in self.mm:
			args['direct'] = m['direct']
			if m['direct'] == 'F':
				args['start'] = m['start']+self.offset
				args['end'] = m['end']+self.offset
			else:
				args['start'] = (self.offset+self.seqlen)-m['end']
				args['end'] = (self.offset+self.seqlen)-m['start']
			try:
				if m['TSD_status'] == True:
					if groups:
						if m['direct'] == 'F':
							seq = self.seq.lower()
						else:
							seq = self._revcomp(self.seq).lower()
						for g in groups:
							start, end = m['%s_start' % g], m['%s_end' % g]
							seq = seq[:start] + m['%s_seq' % g].upper() + seq[end:]
						args['seq'] = seq[m['start']:m['end']]
					else:
						args['seq'] = m['seq']
					args['length'] = len(m['TSD_1_seq'])
					args['score'] = m['TSD_score']
					args['mm_count'] = m['TSD_mismatches']
					mm.append(self.__class__.outformat[formattype] % args)
					if self.cfg['verbose'] == 1:
						print("   writing %(name)s %(direct)s %(start)s:%(end)s: TSD found!" % args)
				else:
					if self.cfg['verbose'] == 1:
						print("   skipping %(name)s %(direct)s %(start)s:%(end)s: no TSD!" % args)
					continue
			except KeyError:
				if self.cfg['verbose'] == 1:
					print("   skipping %(name)s %(direct)s %(start)s:%(end)s: ERROR!" % args)
		return ''.join(mm)

	def pattern_matches(self, groups=[]):
		"""Output matches, coordinates and other data in FASTA format."""
	
		mm = []
		args = {'name': self.name} 
		for m in self.mm:
			if groups:
				if m['direct'] == 'F':
					seq = self.seq.lower()
				else:
					seq = self._revcomp(self.seq).lower()
				for g in groups:
					start, end = m['%s_start' % g], m['%s_end' % g]
					seq = seq[:start] + m['%s_seq' % g].upper() + seq[end:]
				#if as_motif:
				#	for k in m:
				#		km = re.match("(spacer_\d)_seq", k)
				#		if km:
				#			start, end = m['%s_start' % km.group(1)], m['%s_end' % km.group(1)]
				#			seq = seq[:start] + len(m['%s_seq' % km.group(1)]) * 'N' + seq[end:]
				args['seq'] = seq[m['start']:m['end']]
			else:
				args['seq'] = m['seq']
			args['direct'] = m['direct']
			#args['length'] = len(m['TSD_1_seq'])
			#args['score'] = m['TSD_score']
			#args['mm_count'] = m['TSD_mismatches']
			if m['direct'] == 'F':
				args['start'] = m['start']+self.offset
				args['end'] = m['end']+self.offset
			else:
				args['start'] = (self.offset+self.seqlen)-m['end']
				args['end'] = (self.offset+self.seqlen)-m['start']
			args['name'] += "_%s-%s" % (args['start'], args['end'])
			mm.append(self.__class__.outformat[formattype] % args)
		return ''.join(mm)
	
	# METHODS FOR TSD RECOGNITION

	def get_best_match(self, seq1, seq2):
		"""Search in two sequences for similar subsequences. Mismatches up to
		the value of MISMATCH_TOLERANCE are accepted."""
	
		rseqlen = len(seq2)
		mm = ()
		if 'F' in self.cfg['TSD_ORIENTATION']:
			offset = 0
			while 1:
				m = self.get_seed(seq1, seq2, offset)
				if not m:
					break
				em = self.extend_match(seq1, seq2, m)
				if not mm or em[3] > mm[3]:
					mm = em
				offset = em[0][1]
		if 'R' in self.cfg['TSD_ORIENTATION']:
			seq3 = self._revcomp(seq2)
			offset = 0
			while 1:
				m = self.get_seed(seq1, seq3, offset)
				if not m:
					break
				em = self.extend_match(seq1, seq3, m, 'R')
				if not mm or em[3] > mm[3]:
					s = rseqlen - em[1][1];
					em[1][1] = rseqlen - em[1][0];
					em[1][0] = s;
					mm = em
				offset = em[0][1]
		return mm

	def get_seed(self, seq1, seq2, offset=0):
		"""A window of the size of MIN_WORDSIZE shifts over sequence 1 and
		a search for all exact matches of this subsequence in sequence 2 is
		performed. All matches and their coordinates are returned. These
		serve as seed for extension."""
	
		seqlen = len(seq1)
		for ws in range(offset, seqlen-self.cfg['TSD_MIN_WORDSIZE'], 1):
			p = seq1[ws:min(ws+self.cfg['TSD_MIN_WORDSIZE'], seqlen)]
			i = seq2.find(p)
			if i > -1:
				return (p, ws, i)
		return None
	
	def extend_match(self, seq1, seq2, m, typ='F'):
		"""Try to extend given matches of size MIN_WORDSIZE to the right 
		and to the left until MISMATCH_TOLERANCE is reached. Terminal
		mismatches will be clipped."""
	
		mismatches = 0
		end_mm = 0
		start_mm = 0
		is_end = 0

		# The seed

		m1 = [m[1], m[1]+self.cfg['TSD_MIN_WORDSIZE']-1]
		m2 = [m[2], m[2]+self.cfg['TSD_MIN_WORDSIZE']-1]
		
		# Now the extension

		while 1:
			#if mismatches > MISMATCH_TOLERANCE:
			#	raise StandardError("SystematicError: mismatches exceed MISMATCH_TOLERANCE!")
			if not is_end & 1:
				m1[1] += 1
				m2[1] += 1
				if m1[1] < len(seq1) and m2[1] < len(seq2):

					# Not at right border
					if seq1[m1[1]].upper() == seq2[m2[1]].upper():

						# Position is equal
						if end_mm:

							# The first fitting base after 1 or more mismatches
							mismatches += end_mm
							end_mm = 0

					else:

						# Position is not equal
						# add a mismatch for this direction
						end_mm +=1

						if mismatches + end_mm > self.cfg['TSD_MISMATCH_TOLERANCE']:

							# This mismatch end exceeds tolerance:
							# end extension and forget about the last pos
							is_end |= 1
							m1[1] -= end_mm
							m2[1] -= end_mm					
							end_mm = 0

				else:

					# Reached the right border.
					is_end |= 1

					# Clean up: 
					# if it ends with mismatches, discard them.
					if end_mm:
						m1[1] -= end_mm
						m2[1] -= end_mm
						end_mm = 0
					else:
						m1[1] -= 1
						m2[1] -= 1

			if not is_end & 2:
				m1[0] -= 1
				m2[0] -= 1
				if m1[0] >= 0 and m2[0] >= 0:

					# Not at left border
					if seq1[m1[0]].upper() == seq2[m2[0]].upper():

						# Position is equal
						if start_mm:

							# The first fitting base after 1 or more mismatches
							mismatches += start_mm
							start_mm = 0

					else:

						# Position is not equal:
						# add a mismatch for this direction
						start_mm +=1

						if mismatches + start_mm > self.cfg['TSD_MISMATCH_TOLERANCE']:

							# This mismatch end exceeds tolerance:
							# end this extension and forget about the last pos.
							is_end |= 2
							m1[0] += start_mm
							m2[0] += start_mm
							start_mm = 0

				else:

					# Reached the right border.
					is_end |= 2

					# Clean up: 
					# if it ends with mismatches, discard them.
					if start_mm:
						m1[0] += start_mm
						m2[0] += start_mm
						start_mm = 0
					else:
						m1[0] += 1
						m2[0] += 1

			if is_end == 3 or mismatches == self.cfg['TSD_MISMATCH_TOLERANCE']:
				break 

		mismatches -= end_mm + start_mm
		m1[0] += start_mm
		m1[1] -= end_mm
		m2[0] += start_mm
		m2[1] -= end_mm
		score = m1[1] - m1[0] + 1 - mismatches*self.cfg['TSD_MISMATCH_PENALTY']
		return (m1, m2, mismatches, score, typ)


###########
# HELPERS #
###########

def run(seqfile, **kwargs):
	"""The run-function is responsible for the analysis."""

	if kwargs.setdefault('verbose', 0):
		print("Run started: %s" % time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

	# check filetype (fasta or csv)

	if not seems_to_be_fasta(seqfile):
		exit_on_error(3, seqfile)

	# Creating the instances, opening the file handle(s) for the result file(s)
	# and defining the variables.
	
	fi = FastaIterator(seqfile, **kwargs)
	sf = SINEFinder(**kwargs)
	
	matchfile = '.'.join(seqfile.split('.')[:-1]) + "-matches"
	fw = {}
	if kwargs['OUTTYPE'] in ('fasta', 'both'):
		fw['fasta'] = open("%s.fasta" % matchfile, 'a')
	if kwargs['OUTTYPE'] in ('csv', 'both'):
		fw['csv'] = open("%s.csv" % matchfile, 'a')

	i, id, seq, offset = 0, '', '', 0

	# start processing

	while 1:
		e = next(fi)
		if e:
			(id, seq, offset) = e
			if kwargs['verbose'] == 1:
				print("\n   processing (%s) '%s', segment %s:%s" % (i, id, offset, offset+len(seq)), 'SEQLEN=', len(seq))
			sf.set_sequence(id, seq, offset)
			sf.search(kwargs['TSD_ORIENTATION'])
			sf.evaluate_TSD()
			if kwargs['OUTTYPE'] in ('fasta', 'both'):
				fw['fasta'].write(sf.matches_as_fasta(['TSD_1', 'a_box', 'b_box', 'polyA', 'TSD_2']))
			if kwargs['OUTTYPE'] in ('csv', 'both'):
				fw['csv'].write(sf.matches_as_csv(['TSD_1', 'a_box', 'b_box', 'polyA', 'TSD_2']))
			i += 1
		else:
			break

	# clean up

	for k in fw:
		fw[k].close()

	if kwargs['verbose'] == 1:
		cfgi = list(options.items())
		cfgi.sort()
		cfgt = "\n".join(["   % -30s = %s" % i for i in cfgi])
		print("\nSINEFinder-run with config: \n%s" % cfgt)
		print("Run terminated: %s" % time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))


############################
# V2 RELAXED SCANNER ENGINE #
############################

V2_A_ALLOWED = ("GA", "CGA", "T", "G", "G")
V2_B_ALLOWED = ("G", "T", "T", "C", "AG", "A")
# Motifs used by the existing SINE_Scan 5S proposal channel.  They are fixed
# biological priors and are never derived from this experiment's gold data.
V2_5S_A_ALLOWED = ("ATC", "AG", "G", "CT", "CT", "A", "A", "G", "C")
V2_5S_B_ALLOWED = ("AG", "T", "G", "G", "AG", "ATG", "G", "A", "C")


def v2_revcomp(seq):
	table = str.maketrans(
		'GATCRYMKSWHBVDNXgatcrymkswhbvdnx-.',
		'CTAGYRKMSWDVBHNXctagyrkmswdvbhnx-.')
	return seq.translate(table)[::-1]


class V2StrictFinder(SINEFinder):
	"""V1 search semantics with a linear-time reverse-complement helper."""

	def _revcomp(self, seq):
		return v2_revcomp(seq)


def v2_motif_mismatches(word, allowed):
	"""Return Hamming-style mismatches against a degenerate motif."""

	word = word.upper()
	if len(word) != len(allowed):
		return len(allowed)
	return sum(base not in choices for base, choices in zip(word, allowed))


def v2_exact_pattern(allowed):
	return "".join(base if len(base) == 1 else "[%s]" % base for base in allowed)


def v2_motif_hits(seq, allowed, max_mismatch, kind=None):
	"""Find overlapping motif hits, using conserved anchors for 1-mm scans."""

	seq = seq.upper()
	exact = v2_exact_pattern(allowed)
	patterns = [exact]
	if max_mismatch:
		if kind == 'a':
			patterns += ["..TGG", "[GA][CGA].GG", "[GA][CGA]T.G", "[GA][CGA]TG."]
		elif kind == 'b':
			patterns += ["GTTC..", ".TTC[AG]A", "G.TC[AG]A", "GT.C[AG]A", "GTT.[AG]A"]
		else:
			patterns += [exact[:i] + "." + exact[i + 1:] for i in range(len(exact))]
	regex = re.compile("(?=(%s))" % "|".join("(?:%s)" % p for p in patterns), re.I)
	hits = {}
	for match in regex.finditer(seq):
		start = match.start()
		word = seq[start:start + len(allowed)]
		mm = v2_motif_mismatches(word, allowed)
		if mm <= max_mismatch:
			hits[start] = (start, word, mm)
	return [hits[pos] for pos in sorted(hits)]


def v2_pair_motifs(a_hits, b_hits, a_len, spacer_min, spacer_max):
	b_positions = [hit[0] for hit in b_hits]
	for a_hit in a_hits:
		lo = a_hit[0] + a_len + spacer_min
		hi = a_hit[0] + a_len + spacer_max
		left = bisect.bisect_left(b_positions, lo)
		right = bisect.bisect_right(b_positions, hi)
		for b_hit in b_hits[left:right]:
			yield a_hit, b_hit


def v2_tail_evidence(seq, start, stop, policy, run_min, window_bp, at_cutoff):
	"""Collect tail evidence even when no tail passes the configured policy."""

	start = max(0, start)
	stop = min(len(seq), stop)
	region = seq[start:stop].upper()
	threshold = max(6, run_min) if policy == 'hard' else run_min
	run_match = re.search(r"A{%s,}|T{%s,}" % (threshold, threshold), region)
	best_run = len(run_match.group()) if run_match else 0
	run_end = start + run_match.end() if run_match else None
	best_fraction = 0.0
	fraction_end = None
	if policy == 'soft' and window_bp > 0 and len(region) >= window_bp:
		at_count = sum(base in 'AT' for base in region[:window_bp])
		best_count = at_count
		if float(at_count) / window_bp >= at_cutoff:
			fraction_end = start + window_bp
		else:
			for i in range(window_bp, len(region)):
				at_count += int(region[i] in 'AT') - int(region[i - window_bp] in 'AT')
				if at_count > best_count:
					best_count = at_count
				if float(at_count) / window_bp >= at_cutoff:
					fraction_end = start + i + 1
					break
		best_fraction = float(best_count) / window_bp
	elif run_match:
		best_fraction = 1.0
	if policy == 'hard':
		passed = best_run >= max(6, run_min)
		tail_end = run_end if passed else None
	else:
		passed = run_end is not None or fraction_end is not None
		ends = [value for value in (run_end, fraction_end) if value is not None]
		tail_end = min(ends) if ends else None
	tail_start = (
		start + run_match.start() if run_match else
		(fraction_end - window_bp if fraction_end is not None else None))
	return {
		'passed': passed,
		'end': tail_end,
		'start': tail_start,
		'poly_run': best_run,
		'poly_window_at_fraction': round(best_fraction, 4),
	}


def v2_candidate_length_bucket(length, preferred_min=80, preferred_max=600,
		hard_min=60, hard_max=800):
	"""Return a gold-independent biological plausibility tier for a SINE span."""

	if preferred_min <= length <= preferred_max:
		return 2
	if hard_min <= length <= hard_max:
		return 1
	return 0


def v2_tail_options(seq, start, stop, run_min, at_window_bp):
	"""Enumerate hard poly(A/T) tails instead of stopping at the first run.

	This is deliberately independent of gold sequences.  ``start`` and ``stop``
	are the configured structural search interval downstream of the B box.
	"""

	start = max(0, start)
	stop = min(len(seq), stop)
	region = seq[start:stop].upper()
	threshold = max(6, run_min)
	options = []
	for match in re.finditer(r"A{%s,}|T{%s,}" % (threshold, threshold), region):
		tail_start = start + match.start()
		tail_end = start + match.end()
		window_start = max(start, tail_end - max(1, at_window_bp))
		window = seq[window_start:tail_end].upper()
		at_fraction = (
			float(sum(base in 'AT' for base in window)) / len(window)
			if window else 0.0)
		options.append({
			'passed': True,
			'start': tail_start,
			'end': tail_end,
			'poly_run': len(match.group()),
			'poly_window_at_fraction': round(at_fraction, 4),
		})
	return options


def v2_structural_evidence_pass(a_hit, b_hit, tail, tsd, args):
	"""Apply the frozen relaxed-channel evidence gates to one tail option."""

	mismatch_total = a_hit[2] + b_hit[2]
	if args.tsd_policy == 'hard':
		if mismatch_total == 0:
			return tsd['tier'] == 'strong'
		if mismatch_total == 1:
			return (
				tsd['score'] >= args.single_mm_tsd_cutoff and
				tail['poly_run'] >= args.single_mm_poly_run_min)
		return (
			tsd['score'] >= args.double_mm_tsd_cutoff and
			tail['poly_run'] >= args.double_mm_poly_run_min)

	if mismatch_total == 0:
		if tsd['tier'] == 'strong':
			return True
		if tsd['tier'] == 'weak':
			return (
				tsd['score'] >= 9 and
				tail['poly_run'] >= 10 and
				tail['poly_window_at_fraction'] >= max(0.90, args.poly_at_fraction))
		return (
			tail['poly_run'] >= 15 and
			tail['poly_window_at_fraction'] >= 1.0 and
			25 <= b_hit[0] - (a_hit[0] + len(V2_A_ALLOWED)) <= 50)
	if mismatch_total == 1:
		return (
			tsd['score'] >= args.single_mm_tsd_cutoff + args.soft_single_mm_tsd_bonus and
			tail['poly_run'] >= args.single_mm_poly_run_min)
	return (
		tsd['score'] >= args.double_mm_tsd_cutoff + args.soft_double_mm_tsd_bonus and
		tail['poly_run'] >= args.double_mm_poly_run_min + args.soft_double_mm_poly_run_bonus)


def v2_tail_rank(tail, tsd, candidate_len, b_box_end, args):
	"""Gold-free lexicographic rank for valid tails from one A/B-box pair.

	The order is: plausible SINE-length tier, TSD tier, TSD score, homopolymer
	run, local A/T fraction, nearer tail, then shorter candidate.  Candidate
	length is never used as a positive "longest is best" criterion.
	"""

	tsd_tier = {'absent': 0, 'weak': 1, 'strong': 2}.get(tsd['tier'], 0)
	length_bucket = v2_candidate_length_bucket(
		candidate_len,
		args.tail_preferred_min_len,
		args.tail_preferred_max_len,
		args.tail_hard_min_len,
		args.tail_hard_max_len)
	tail_start = tail['start'] if tail.get('start') is not None else tail['end']
	tail_distance = max(0, tail_start - b_box_end)
	return (
		length_bucket,
		tsd_tier,
		min(tsd['score'], 30),
		min(tail['poly_run'], 20),
		tail['poly_window_at_fraction'],
		-tail_distance,
		-candidate_len,
	)


def v2_tandem_tail(seq, start, stop):
	region = seq[max(0, start):min(len(seq), stop)].upper()
	match = re.search(r"([ACGT]{2,6})\1{2,}", region)
	if not match:
		return None
	return max(0, start) + match.end()


def v2_tsd_evidence(seq, left_boundary, right_boundary, weak_cutoff):
	left_start = max(0, left_boundary - 40)
	right_end = min(len(seq), right_boundary + 40)
	left = seq[left_start:left_boundary]
	right = seq[right_boundary:right_end]
	finder = V2StrictFinder(TSD_ORIENTATION='F')
	match = finder.get_best_match(left, right) if left and right else ()
	if not match:
		return {'tier': 'absent', 'len': 0, 'score': 0, 'mismatches': 0,
			'start': left_boundary, 'end': right_boundary}
	score = match[3]
	tier = 'strong' if score >= 10 else ('weak' if score >= weak_cutoff else 'absent')
	if tier == 'absent':
		return {'tier': tier, 'len': 0, 'score': score, 'mismatches': match[2],
			'start': left_boundary, 'end': right_boundary}
	return {
		'tier': tier,
		'len': match[0][1] - match[0][0] + 1,
		'score': score,
		'mismatches': match[2],
		'start': left_start + match[0][0],
		'end': right_boundary + match[1][1] + 1,
	}


def v2_oriented_coordinates(start, end, seqlen, direct):
	if direct == 'F':
		return start, end
	return seqlen - end, seqlen - start


def v2_make_candidate(name, oriented, direct, start, end, diag):
	abs_start, abs_end = v2_oriented_coordinates(start, end, len(oriented), direct)
	diag = diag.copy()
	diag.update({
		'candidate_id': "%s_%s-%s" % (name, abs_start, abs_end),
		'chrom': name,
		'start0': abs_start,
		'end': abs_end,
		'strand': direct,
	})
	return {
		'name': name,
		'direct': direct,
		'start': abs_start,
		'end': abs_end,
		'seq': oriented[start:end],
		'diag': diag,
	}


def v2_strict_candidates(name, seq):
	"""Run the frozen V1 search objects and expose strict-tier diagnostics.

	V1 scans 10 kb chunks with a 1 kb overlap.  Reproduce that behavior even
	when relaxed mode receives a much larger outer pipeline slice: restarting
	the regex in every overlap can expose a valid alternative that a preceding
	overlapping match consumed in a sequence-wide scan.
	"""

	chunk_size = 10000
	overlap = 1000
	step = chunk_size - overlap
	candidates = {}
	for chunk_start in range(0, len(seq), step):
		chunk = seq[chunk_start:chunk_start + chunk_size]
		if not chunk:
			break
		finder = V2StrictFinder(TSD_ORIENTATION='FR')
		finder.set_sequence(name, chunk, chunk_start)
		finder.search('FR')
		finder.evaluate_TSD()
		for match in finder.mm:
			if not match.get('TSD_status'):
				continue
			direct = match['direct']
			oriented = chunk if direct == 'F' else finder._revcomp(chunk)
			if direct == 'F':
				abs_start = chunk_start + match['start']
				abs_end = chunk_start + match['end']
			else:
				abs_start = chunk_start + len(chunk) - match['end']
				abs_end = chunk_start + len(chunk) - match['start']
			poly = match['polyA_seq']
			diag = {
				'tier': 'strict', 'channel': 'legacy_strict',
				'a_box_seq': match['a_box_seq'].upper(), 'a_box_mismatches': 0,
				'b_box_seq': match['b_box_seq'].upper(), 'b_box_mismatches': 0,
				'ab_spacing': len(match['spacer_1_seq']),
				'poly_run': len(poly), 'poly_window_at_fraction': 1.0,
				'tsd_len': len(match['TSD_1_seq']), 'tsd_tier': 'strong',
				'tsd_score': match['TSD_score'],
				'tsd_mismatches': match['TSD_mismatches'], 'total_score': 10,
				'pass_reasons': 'v1_exact_ab,hard_tail,strong_tsd',
				'candidate_id': "%s_%s-%s" % (name, abs_start, abs_end),
				'chrom': name, 'start0': abs_start, 'end': abs_end,
				'strand': direct,
			}
			candidate = {
				'name': name, 'direct': direct,
				'start': abs_start, 'end': abs_end,
				'seq': oriented[match['start']:match['end']],
				'diag': diag,
			}
			key = (abs_start, abs_end, direct, candidate['seq'].upper())
			candidates.setdefault(key, candidate)
		if chunk_start + chunk_size >= len(seq):
			break
	return [candidates[key] for key in sorted(candidates)]


def v2_structural_candidates(name, seq, args):
	candidates = []
	for direct, oriented in (('F', seq.upper()), ('R', v2_revcomp(seq.upper()))):
		a_hits = v2_motif_hits(oriented, V2_A_ALLOWED, args.a_max_mismatch, 'a')
		b_hits = v2_motif_hits(oriented, V2_B_ALLOWED, args.b_max_mismatch, 'b')
		for a_hit, b_hit in v2_pair_motifs(
				a_hits, b_hits, len(V2_A_ALLOWED), args.ab_spacer_min, args.ab_spacer_max):
			b_box_end = b_hit[0] + len(V2_B_ALLOWED)
			search_start = b_box_end + 20
			search_stop = b_box_end + args.downstream_max
			if args.tail_selection == 'structural_best':
				if args.poly_policy != 'hard':
					raise ValueError(
						"--tail-selection structural_best currently requires --poly-policy hard")
				tail_options = v2_tail_options(
					oriented, search_start, search_stop,
					args.poly_run_min, args.tail_at_window_bp)
			else:
				tail = v2_tail_evidence(
					oriented, search_start, search_stop,
					args.poly_policy, args.poly_run_min, args.poly_window_bp,
					args.poly_at_fraction)
				tail_options = [tail] if tail['passed'] else []

			accepted = []
			for tail in tail_options:
				tsd = v2_tsd_evidence(
					oriented, a_hit[0], tail['end'], args.tsd_weak_cutoff)
				if not v2_structural_evidence_pass(a_hit, b_hit, tail, tsd, args):
					continue
				candidate_len = tsd['end'] - tsd['start']
				rank = v2_tail_rank(tail, tsd, candidate_len, b_box_end, args)
				accepted.append((rank, tail, tsd, candidate_len))
			if not accepted:
				continue

			# ``first`` remains byte-compatible with the existing relaxed channel;
			# structural_best is a separate ablation and never consults gold data.
			if args.tail_selection == 'first':
				rank, tail, tsd, candidate_len = accepted[0]
			else:
				rank, tail, tsd, candidate_len = max(accepted, key=lambda item: item[0])

			motif_score = (2 - a_hit[2]) + (2 - b_hit[2])
			tail_score = 3 if tail['poly_run'] >= 6 else (2 if tail['poly_run'] >= args.poly_run_min else 1)
			tsd_score = 3 if tsd['tier'] == 'strong' else (1 if tsd['tier'] == 'weak' else 0)
			total = motif_score + tail_score + tsd_score
			reasons = [
				'relaxed_ab', 'tail_%s' % args.poly_policy,
				'tail_select_%s' % args.tail_selection, 'tsd_%s' % tsd['tier']]
			diag = {
				'tier': 'relaxed', 'channel': 'relaxed_ab',
				'a_box_seq': a_hit[1], 'a_box_mismatches': a_hit[2],
				'b_box_seq': b_hit[1], 'b_box_mismatches': b_hit[2],
				'ab_spacing': b_hit[0] - (a_hit[0] + len(V2_A_ALLOWED)),
				'poly_run': tail['poly_run'],
				'poly_window_at_fraction': tail['poly_window_at_fraction'],
				'tsd_len': tsd['len'], 'tsd_tier': tsd['tier'], 'tsd_score': tsd['score'],
				'tsd_mismatches': tsd['mismatches'], 'total_score': total,
				'tail_selection_mode': args.tail_selection,
				'tail_option_count': len(tail_options),
				'tail_accepted_count': len(accepted),
				'tail_start': tail['start'], 'tail_end': tail['end'],
				'tail_distance_from_b': max(
					0, (tail['start'] if tail.get('start') is not None else tail['end']) - b_box_end),
				'candidate_length': candidate_len,
				'candidate_length_bucket': rank[0],
				'tail_rank_key': '|'.join(str(value) for value in rank),
				'pass_reasons': ','.join(reasons),
			}
			candidates.append(v2_make_candidate(
				name, oriented, direct, tsd['start'], tsd['end'], diag))
	return candidates


def v2_generic_candidates(name, seq, args):
	"""Non-tRNA channel based on SINE_Scan's published 5S motif pair."""

	if not args.enable_generic_channel:
		return []
	candidates = []
	for direct, oriented in (('F', seq.upper()), ('R', v2_revcomp(seq.upper()))):
		a_hits = v2_motif_hits(oriented, V2_5S_A_ALLOWED, 0)
		b_hits = v2_motif_hits(oriented, V2_5S_B_ALLOWED, 0)
		for a_hit, b_hit in v2_pair_motifs(a_hits, b_hits, 9, 20, 70):
			tail = v2_tail_evidence(
				oriented, b_hit[0] + 9 + 20, b_hit[0] + 9 + 500,
				args.poly_policy, args.poly_run_min, args.poly_window_bp,
				args.poly_at_fraction)
			tandem_end = v2_tandem_tail(oriented, b_hit[0] + 9 + 20, b_hit[0] + 9 + 500)
			tail_end = tail['end'] or tandem_end
			if tail_end is None:
				continue
			tsd = v2_tsd_evidence(oriented, a_hit[0], tail_end, args.tsd_weak_cutoff)
			tail_score = 2 if tail['passed'] or tandem_end is not None else 0
			tsd_points = 3 if tsd['tier'] == 'strong' else (1 if tsd['tier'] == 'weak' else 0)
			total = 4 + tail_score + tsd_points
			# The 5S motifs are a separate proposal prior, so require a strong
			# independent TSD to keep this channel within the global count guard.
			passed = tsd['tier'] == 'strong'
			if not passed:
				continue
			diag = {
				'tier': 'relaxed', 'channel': 'five_s_sinescan',
				'a_box_seq': a_hit[1], 'a_box_mismatches': 0,
				'b_box_seq': b_hit[1], 'b_box_mismatches': 0,
				'ab_spacing': b_hit[0] - (a_hit[0] + 9),
				'poly_run': tail['poly_run'],
				'poly_window_at_fraction': tail['poly_window_at_fraction'],
				'tsd_len': tsd['len'], 'tsd_tier': tsd['tier'], 'tsd_score': tsd['score'],
				'tsd_mismatches': tsd['mismatches'], 'total_score': total,
				'pass_reasons': 'five_s_sinescan,tail_repeat,tsd_%s' % tsd['tier'],
			}
			candidates.append(v2_make_candidate(
				name, oriented, direct, tsd['start'], tsd['end'], diag))
	return candidates


def v2_deduplicate_candidates(candidates):
	"""Deterministically collapse channels while retaining provenance."""

	merged = {}
	for candidate in sorted(candidates, key=lambda c: (
			c['name'], c['start'], c['end'], c['direct'], c['diag']['channel'])):
		key = (candidate['name'], candidate['start'], candidate['end'],
			candidate['direct'], candidate['seq'].upper())
		# The relaxed reconstruction can choose a narrower TSD than V1 for the
		# same exact motif pair.  Keep the frozen strict bounds and attach the
		# relaxed provenance instead of emitting a biological duplicate.
		if key not in merged:
			for existing_key, existing in merged.items():
				same_motifs = (
					existing['diag'].get('a_box_seq') == candidate['diag'].get('a_box_seq') and
					existing['diag'].get('b_box_seq') == candidate['diag'].get('b_box_seq'))
				contained = (
					existing['start'] <= candidate['start'] and existing['end'] >= candidate['end'])
				if (candidate['diag']['tier'] != 'strict' and
						existing['name'] == candidate['name'] and
						existing['direct'] == candidate['direct'] and
						existing['diag']['tier'] == 'strict' and same_motifs and contained):
					key = existing_key
					break
		if key not in merged:
			merged[key] = candidate
			continue
		current = merged[key]
		channels = set(current['diag']['channel'].split(',')) | set(candidate['diag']['channel'].split(','))
		reasons = set(current['diag']['pass_reasons'].split(',')) | set(candidate['diag']['pass_reasons'].split(','))
		current['diag']['channel'] = ','.join(sorted(channels))
		current['diag']['pass_reasons'] = ','.join(sorted(reasons))
		if candidate['diag']['tier'] == 'strict':
			current['diag']['tier'] = 'strict'
	return [merged[key] for key in sorted(merged)]


def v2_encode_diagnostics(diag):
	payload = json.dumps(diag, sort_keys=True, separators=(',', ':')).encode('utf-8')
	return base64.urlsafe_b64encode(payload).decode('ascii')


def v2_relaxed_run(seqfile, args):
	matchfile = '.'.join(seqfile.split('.')[:-1]) + "-matches.fasta"
	iterator = FastaIterator(seqfile, RUNTYPE='seqwise')
	with open(matchfile, 'w') as output:
		while 1:
			entry = next(iterator)
			if not entry:
				break
			name, seq, offset = entry
			candidates = v2_strict_candidates(name, seq)
			candidates += v2_structural_candidates(name, seq, args)
			candidates += v2_generic_candidates(name, seq, args)
			for candidate in v2_deduplicate_candidates(candidates):
				diag = candidate['diag']
				header = (
					">%(name)s_%(start)s-%(end)s %(direct)s %(start)s:%(end)s "
					"TSD-len=%(tsd_len)s;TSD-score=%(tsd_score)s;TSD-mism=%(tsd_mismatches)s "
					"V2DIAG=%(encoded)s\n" % {
						'name': candidate['name'], 'start': candidate['start'],
						'end': candidate['end'], 'direct': candidate['direct'],
						'tsd_len': diag['tsd_len'], 'tsd_score': diag['tsd_score'],
						'tsd_mismatches': diag['tsd_mismatches'],
						'encoded': v2_encode_diagnostics(diag),
					})
				output.write(header)
				output.write(candidate['seq'] + "\n")
	iterator.close()


def v2_relaxed_main(argv):
	parser = argparse.ArgumentParser(description="SINEFinder V2 relaxed proposal scanner")
	parser.add_argument('--a-max-mismatch', type=int, choices=(0, 1), default=0)
	parser.add_argument('--b-max-mismatch', type=int, choices=(0, 1), default=0)
	parser.add_argument('--ab-spacer-min', type=int, default=25)
	parser.add_argument('--ab-spacer-max', type=int, default=50)
	parser.add_argument('--downstream-max', type=int, default=500)
	parser.add_argument('--poly-policy', choices=('hard', 'soft'), default='hard')
	parser.add_argument('--poly-run-min', type=int, default=6)
	parser.add_argument('--poly-window-bp', type=int, default=20)
	parser.add_argument('--poly-at-fraction', type=float, default=0.80)
	parser.add_argument('--tail-selection', choices=('first', 'structural_best'), default='first',
		help='Tail ablation: preserve first-run behavior or rank every hard poly(A/T) option.')
	parser.add_argument('--tail-at-window-bp', type=int, default=20)
	parser.add_argument('--tail-preferred-min-len', type=int, default=80)
	parser.add_argument('--tail-preferred-max-len', type=int, default=600)
	parser.add_argument('--tail-hard-min-len', type=int, default=60)
	parser.add_argument('--tail-hard-max-len', type=int, default=800)
	parser.add_argument('--tsd-policy', choices=('hard', 'soft'), default='hard')
	parser.add_argument('--tsd-weak-cutoff', type=int, default=7)
	parser.add_argument('--single-mm-tsd-cutoff', type=int, default=16)
	parser.add_argument('--single-mm-poly-run-min', type=int, default=7)
	parser.add_argument('--double-mm-tsd-cutoff', type=int, default=20)
	parser.add_argument('--double-mm-poly-run-min', type=int, default=10)
	parser.add_argument('--soft-single-mm-tsd-bonus', type=int, default=2)
	parser.add_argument('--soft-double-mm-tsd-bonus', type=int, default=4)
	parser.add_argument('--soft-double-mm-poly-run-bonus', type=int, default=1)
	parser.add_argument('--enable-generic-channel', action='store_true')
	parser.add_argument('--emit-diagnostics', action='store_true')
	parser.add_argument('seqfile')
	args = parser.parse_args(argv[1:])
	if args.ab_spacer_min > args.ab_spacer_max:
		parser.error('--ab-spacer-min must not exceed --ab-spacer-max')
	if not 0.0 <= args.poly_at_fraction <= 1.0:
		parser.error('--poly-at-fraction must be between 0 and 1')
	if args.tail_preferred_min_len > args.tail_preferred_max_len:
		parser.error('--tail-preferred-min-len must not exceed --tail-preferred-max-len')
	if args.tail_hard_min_len > args.tail_hard_max_len:
		parser.error('--tail-hard-min-len must not exceed --tail-hard-max-len')
	if not (
			args.tail_hard_min_len <= args.tail_preferred_min_len <=
			args.tail_preferred_max_len <= args.tail_hard_max_len):
		parser.error('preferred tail length range must be inside hard tail length range')
	if args.tail_at_window_bp <= 0:
		parser.error('--tail-at-window-bp must be positive')
	v2_relaxed_run(args.seqfile, args)


##############
#### MAIN ####
##############

def consume_v2_cli_options(argv):
	"""Remove V2-only options before delegating to the frozen V1 CLI.

	Legacy mode intentionally executes the original implementation below without
	changing any scanner defaults or search behavior.  Keeping the compatibility
	layer this small makes byte-for-byte output comparisons meaningful.
	"""

	mode = 'legacy'
	while '--mode' in argv:
		i = argv.index('--mode')
		if i + 1 >= len(argv):
			raise ValueError("missing option for '--mode'")
		mode = argv[i + 1]
		del argv[i:i + 2]
	if mode not in ('legacy', 'relaxed'):
		raise ValueError("unsupported V2 mode: '%s'" % mode)
	return mode

def main():
	"""
	The main-function:
	 - utilizing commandline arguments or prompting for arguments in interactive mode
	 - and calling the run-function for analysis.
	"""

	try:
		mode = consume_v2_cli_options(sys.argv)
		if mode == 'relaxed':
			return v2_relaxed_main(sys.argv)

		# Help needed?

		if '-d' in sys.argv:
			sys.stdout.write(__description__)
			sys.exit()

		if '-h' in sys.argv or '-help' in sys.argv:
			sys.stdout.write(__usage__ % options)
			sys.exit()

		if '-v' in sys.argv:
			sys.stdout.write(__version__ % (__version_no__, __version_date__))
			sys.exit()

		# Under which mode should sine_finder run?

		if len(sys.argv) == 1: 

			# No arguments = interactive mode

			title = " %s (version: %s) " % (__program_name__, __version_no__)
			section = "\n*** %s ***"
			subsection = "\n%s"
			argument = "% -30s = %s"

			print()
			print("%s%s%s" % ('#'*5, '#'*len(title), '#'*5))
			print("%s%s%s" % ('#'*5, title, '#'*5))
			print("%s%s%s" % ('#'*5, '#'*len(title), '#'*5))
			print()
			print("Quit program at any prompt with %s" % (" or ".join(list(EXITCHAR))))

			while 1:

				# - Get infiles by browsing through directories.
				#   Only files with supported extensions for fasta files are shown.
	
				while 1:
	
					ff = [f for f in os.listdir('.') if os.path.isfile(os.path.join('.', f)) and not f.startswith('.') and filter_extension(f)]
					dd = [f for f in os.listdir('.') if os.path.isdir(os.path.join('.', f))]
					ddi = ["CHANGE DIR TO..." + d for d in dd]
					files = [('..', 'UP ONE DIR')] + list(zip(dd, ddi)) + list(zip(ff, ff))
					
					print(section % "SEQUENCE FILE")
					print(subsection % ("Fasta files in directory \n\t'%s'" % os.path.abspath('.')))
					fname = prompter(
						'Select the file to be analysed',
						options=files, 
						input_required=True
						)
	
					if os.path.isdir(fname):
						os.chdir(fname)
					else:
						infile = os.path.basename(fname)
						filesize = os.path.getsize(fname)
						break
	
				# - Selection of the way files should be read and processed

				runtypes = [
					('chunkwise', 'chunkwise (process subsequences of defined size)'), 
					('seqwise', 'seqwise (search sequence by sequence)')
					]

				print(section % 'PROCESSING TYPE')
				options['RUNTYPE'] = prompter(
					'Select a type', 
					options=runtypes, 
					input_required=True, 
					default=0, 
					note="default: %s" % runtypes[0][0]
					)

				# For chunkwise processing of files prompting for some parameters.
	
				if options['RUNTYPE'] == 'chunkwise':
				
					options['CHUNKSIZE'] = int(prompter(
						'Define chunk size', 
						default=options['CHUNKSIZE'], 
						validate=is_integer, 
						note="default:%s" % options['CHUNKSIZE'])
						)
					options['OVERLAP'] = int(prompter(
						'Define size of overlap', 
						default=options['OVERLAP'], 
						validate=lambda v: is_integer(v) and int(v) <= options['CHUNKSIZE'], 
						note="default:%s" % options['OVERLAP'])
						)
	
				# Parameters related to pattern search
	
				print(section % 'TSD SEARCH OPTIONS')
				
				options['TSD_MIN_WORDSIZE'] = int(prompter(
					'Minimal wordsize of TSD seed', 
					default=options['TSD_MIN_WORDSIZE'], 
					validate=is_integer, 
					note="default:%s" % options['TSD_MIN_WORDSIZE'])
					)
				options['TSD_MISMATCH_TOLERANCE'] = int(prompter(
					'TSD mismatch tolerance', 
					default=options['TSD_MISMATCH_TOLERANCE'], 
					validate=is_integer, 
					note="default:%s" % options['TSD_MISMATCH_TOLERANCE'])
					)
				options['TSD_MISMATCH_PENALTY'] = int(prompter(
					'TSD mismatch penalty', 
					default=options['TSD_MISMATCH_PENALTY'], 
					validate=is_integer, 
					note="default:%s" % options['TSD_MISMATCH_PENALTY'])
					)
				options['TSD_SCORE_CUTOFF'] = float(prompter(
					'TSD score cutoff', 
					default=options['TSD_SCORE_CUTOFF'], 
					validate=is_float, 
					note="default:%s" % options['TSD_SCORE_CUTOFF'])
					)
				orientations = (('F', 'forward'),('R', 'reverse'),('FR', 'both directions'))
				options['TSD_ORIENTATION'] = prompter(
					'Direction of TSD search', 
					default={'F':'0','R':'1','FR':'2'}[options['TSD_ORIENTATION']], 
					options=orientations, 
					note="default:%s" % {'F':'0','R':'1','FR':'2'}[options['TSD_ORIENTATION']]
					)

				# Other parameters

				verbosity = ((0, 'no'), (1, 'yes'))
				options['verbose'] = int(prompter(
					'Verbose', 
					default=options['verbose'], 
					options=verbosity, 
					note="default:%s" % options['verbose'])
					)
				filetypes = (('fasta', 'fasta file'),('csv', 'tab-delimited file'),('both', 'both types'))
				options['OUTTYPE'] = prompter(
					'Type of result file', 
					default=options['OUTTYPE'], 
					options=filetypes, 
					note="default:%s" % {'fasta':'0','csv':'1','both':'2'}[options['OUTTYPE']]
					)

				# Confirmation
	
				print(section % 'JOB CONFIRMATION')

				for arg in (
					("File", infile),
					("File size", "%s B" % filesize),
					("Processing type", options['RUNTYPE']),
					("Chunk size", ["-", "%s bases" % options['CHUNKSIZE']][options['RUNTYPE'] == 'chunkwise']),
					("Overlap", ["-", "%s bases" % options['OVERLAP']][options['RUNTYPE'] == 'chunkwise']),
					("Minimal wordsize of TSD seed", options['TSD_MIN_WORDSIZE']),
					("TSD mismatch tolerance", options['TSD_MISMATCH_TOLERANCE']),
					("TSD mismatch penalty", options['TSD_MISMATCH_PENALTY']),
					("TSD score cutoff", options['TSD_SCORE_CUTOFF']),
					("Direction of TSD search", options['TSD_ORIENTATION']),
					("Writing result to", '.'.join(infile.split('.')[:-1]) + "-matches + extension(s)"),
					("Type of result file", options['OUTTYPE']),
					("Verbose", ['no', 'yes'][options['verbose']]),
					):
					print(argument % arg) 
				print()
				choice = input("Start job with these arguments: y(es), n(o) or q(uit)? ")
				if choice in 'yY':
					break
				elif choice in 'nN':
					continue
				elif choice in 'qQ':
					sys.exit("\nGood bye!")
				continue

		else:

			# Arguments specified = commandline mode

			# - Get infiles

			if len(sys.argv) < 2 or sys.argv[-1].startswith("-"):
				exit_on_error(13)
	
			if os.path.isfile(sys.argv[-1]):
				infile = sys.argv[-1]
			else:
				exit_on_error(1, sys.argv[-1])

			# - The way infiles should be processed.

			if '-T' in sys.argv:
				try:
					if sys.argv[sys.argv.index('-T')+1] in ('seqwise', 'chunkwise'):
						options['RUNTYPE'] = sys.argv[sys.argv.index('-T')+1]
					else:
						exit_on_error(51, '-T', "in ('seqwise', 'chunkwise')")
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-T')
	
			if options['RUNTYPE'] == 'chunkwise': 
	
				if '-C' in sys.argv:
					try:
						if is_integer_argv('-C'):
							options['CHUNKSIZE'] = int(sys.argv[sys.argv.index('-C')+1])
						else:
							exit_on_error(51, '-C', 'an integer value')
					except (KeyError, ValueError, IndexError):
						exit_on_error(2, '-C')
		
				if '-O' in sys.argv:
					try:
						if is_integer_argv('-O'):						
							options['OVERLAP'] = int(sys.argv[sys.argv.index('-O')+1])
							if options['OVERLAP'] >= options['CHUNKSIZE']:
								exit_on_error(53)
						else:
							exit_on_error(51, '-O', 'an integer value')
					except (KeyError, ValueError, IndexError):
						exit_on_error(2, '-O')
		
			# - arguments for searching TSDs
		
			if '-t' in sys.argv:
				try:
					if is_integer_argv('-t'):
						options['TSD_MISMATCH_TOLERANCE'] = int(sys.argv[sys.argv.index('-t')+1])
					else:
						exit_on_error(51, '-t', 'an integer value')
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-t')
		
			if '-w' in sys.argv:
				try:
					if is_integer_argv('-w'):
						options['TSD_MIN_WORDSIZE'] = int(sys.argv[sys.argv.index('-w')+1])
					else:
						exit_on_error(51, '-w', 'an integer value')
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-w')
		
			if '-p' in sys.argv:
				try:
					if is_integer_argv('-p'):
						options['TSD_MISMATCH_PENALTY'] = int(sys.argv[sys.argv.index('-p')+1])
					else:
						exit_on_error(51, '-p', 'an integer value')
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-p')
		
			if '-s' in sys.argv:
				try:
					if is_float_argv('-s'):
						options['TSD_SCORE_CUTOFF'] = float(sys.argv[sys.argv.index('-s')+1])
					else:
						exit_on_error(51, '-s', 'a float value')
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-s')
		
			if '-o' in sys.argv:
				try:
					if sys.argv[sys.argv.index('-o')+1] in ('F', 'R', 'FR'):
						options['TSD_ORIENTATION'] = sys.argv[sys.argv.index('-o')+1]
					else:
						exit_on_error(51, '-o', "in ('F', 'R', 'FR')")
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-o')
	
			# - Other options
	
			if '-f' in sys.argv:
				try:
					if sys.argv[sys.argv.index('-f')+1] in ('fasta', 'csv', 'both'):
						options['OUTTYPE'] = sys.argv[sys.argv.index('-f')+1]
					else:
						exit_on_error(51, '-f', "in ('fasta', 'csv', 'both')")
				except (KeyError, ValueError, IndexError):
					exit_on_error(2, '-f')
	
			if '-V' in sys.argv:
				options['verbose'] = 1
				print(options)
	
		run(infile, **options)

	except Exception as py_msg:

		# catch unrecognized errors and write pythons error message to
		# STDERR
		sys.stderr.write("%s\n" % py_msg)
		exit_on_error(0)


### main ###

if __name__ == "__main__":
	main()

